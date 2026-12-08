# GPU Kernel Advent — CUDA/Triton learning repo

## What this repo is
A self-paced progression of CUDA and Triton projects for ML, modeled on my Advent of Code 2026 repo in Go
(github.com/aperez32/advent-of-code-2026). Each project has a small hand-checkable case, a realistic case,
and a "Part 2" twist. The full project list is in @docs/curriculum.md.

Goal: learn GPU programming deeply enough to (a) explain every kernel in a technical interview and
(b) contribute real kernel work to open-source projects (llama.cpp, vLLM, PyTorch, etc.), several of which
reject predominantly AI-generated PRs. Resume value comes from understanding, not from code volume.

## How to work with me (important)
- **I drive, Claude types.** I guide the design step by step; Claude writes only the piece I asked for,
  then stops. Never write ahead (a whole file, a whole project, "the rest of it") on its own initiative.
  Goal: I never face a big unfamiliar codebase — I understand each small diff (rich git diff viewer)
  before the next one exists.
- Each step: one small diff, one idea. Comments explain *why* (indexing math, memory layout, sync,
  boundaries). If a step needs a design decision, ask me rather than picking silently.
- After a step, say what's worth noticing or trying (e.g. "change BLOCK to 64 and predict the effect"),
  then wait for my next instruction. Review my own alterations as a tutor.
- I must be able to explain every line in an interview, so quiz me / ask what I expect when useful.
- When reviewing performance, reason from first principles: arithmetic intensity, roofline,
  memory bandwidth vs. compute bound, occupancy, coalescing, bank conflicts. Ask me to profile
  (`ncu`) before guessing. State assumptions and question them.
- Don't overclaim. If a speedup might be measurement noise, a warmup artifact, or a wrong baseline, say so.
- Never write PR descriptions, issue comments, or replies to maintainers for me.

## Repo layout (mirrors the AoC repo)
```
pNN_name/
  kernel.cu         # CUDA version (if applicable)
  kernel_triton.py  # Triton version (if applicable)
  reference.py      # PyTorch reference: the "answer key"
  shapes.py         # TEST shapes (tiny, hand-checkable) and INPUT shapes (realistic)
  NOTES.md          # what I learned, profiler numbers, what didn't work
harness/
  run.py            # python harness/run.py <NN> [--part 1|2] [--impl cuda|triton]
  peaks.py          # this GPU's peak bandwidth / FLOPs, for % of peak reporting
```

## Harness contract
`python harness/run.py 06 --part 2 --impl triton` should:
1. Build/load the implementation (CUDA via `torch.utils.cpp_extension.load` or a CMake-built extension).
2. Run TEST shapes then INPUT shapes; check with `torch.testing.assert_close` (state rtol/atol per dtype).
3. Time with `triton.testing.do_bench` (warmup included), report median time, GB/s or TFLOP/s,
   % of peak, and speedup vs. the PyTorch reference.
4. Print ✅/❌ per shape, like submitting an AoC answer. Fail loudly on mismatch; print max abs error and
   the first mismatching index.

## Environment
- GPU: NVIDIA GeForce RTX 4070 (Ada Lovelace, compute capability 8.9 / `sm_89`, 12 GB GDDR6X,
  ~504 GB/s spec memory bandwidth). Supports FP16, BF16 and FP8 tensor cores.
  Caveat to keep in mind: on GeForce cards, FP16 matmul with FP32 accumulate runs at a reduced rate
  vs. FP16 accumulate — verify against measured cuBLAS numbers rather than assuming spec-sheet peaks.
- 12 GB VRAM limits capstone sizes: GPT-2 small/medium is fine; larger models need quantization.
- OS: Ubuntu 22.04 (native Linux, kernel 6.8), Python 3.10, venv at `.venv/`
- CUDA toolkit / PyTorch / Triton versions: record them in the "Environment check results" section below.
- Profilers: Nsight Compute (`ncu`), Nsight Systems (`nsys`). On Windows/WSL, `ncu` may need
  GPU performance counter access enabled in the NVIDIA Control Panel.

## First session: do these in order, before anything else
### 1. Environment check (use torch)
Write `harness/env_check.py` and run it. It should:
- Print `torch.__version__`, `torch.version.cuda`, `torch.cuda.is_available()`,
  `torch.cuda.get_device_name(0)`, `torch.cuda.get_device_capability(0)` (expect `(8, 9)`),
  total memory, and SM count (`torch.cuda.get_device_properties(0).multi_processor_count`).
- Check `nvcc --version` and that `import triton` works (print its version).
- Correctness smoke test: a random FP32 and FP16 matmul on GPU vs. CPU with `torch.testing.assert_close`.
- Compile and run a trivial custom CUDA kernel via `torch.utils.cpp_extension.load_inline`
  (proves nvcc + PyTorch extension builds work), and a trivial `@triton.jit` vector add
  (proves Triton works). These two are setup boilerplate, so you may write them.
- **Measure achievable peaks** and write them to `harness/peaks.py`, alongside spec numbers:
  - bandwidth: large device-to-device copy (`y.copy_(x)`, count read + write bytes), via `triton.testing.do_bench`
  - FP32, FP16 and BF16 matmul TFLOP/s at a large square size (e.g. 8192) via `torch.matmul`
  The harness reports % of *measured* peak, and also % of spec peak where known.
If anything fails, stop and help me fix the environment before moving on. Record results below.

### 2. Create the GitHub repo
- `git init`, add a `.gitignore` (Python caches, `build/`, `*.so`, `*.o`, `*.ncu-rep`, `*.nsys-rep`, `.venv/`),
  a short `README.md`, and this `CLAUDE.md` + `docs/curriculum.md`.
- Check `gh auth status`. If not logged in, ask me to run `gh auth login` myself; never handle tokens.
- **Before running `gh repo create`, ask me to confirm the repo name and public vs. private.**
  Created: github.com/aperez32/gpu-kernel-learning (public, branch `main`). Then create it, set the remote and push the initial commit.
- Initial commit message: I'll write it, or approve yours.

## Environment check results
Run 2026-12-08 (`.venv/bin/python harness/env_check.py`; all checks ✅):
- Driver 580.196.07 (supports CUDA ≤ 13.0 runtime). nvcc 13.3 at `/usr/local/cuda-13`; `ncu`/`nsys` from same toolkit.
- Python 3.10.12, torch 2.14.1+cu130 (CUDA 13.0), triton 3.8.0, ninja in `.venv/bin`.
  nvcc 13.3 vs torch's 13.0: same major, `load_inline` builds fine.
- RTX 4070, cc (8, 9), 11.59 GiB usable, 46 SMs, 36 MiB L2. Max SM clock 3120 MHz; ~2.5–2.6 GHz under matmul load, 200 W limit.
- Measured peaks (in `harness/peaks.py`):
  | metric | measured | spec | % spec |
  |---|---|---|---|
  | DRAM bandwidth (1 GiB D2D copy, R+W) | 460.5 GB/s | 504.2 | 91% |
  | FP32 matmul 8192³ | 19.8 TFLOP/s | 29.1 | 68% |
  | FP16 matmul (fp32 acc) | 62.6 TFLOP/s | 58.3 | 107% |
  | BF16 matmul (fp32 acc) | 63.6 TFLOP/s | 58.3 | 109% |
  >100% of spec for FP16/BF16 is most likely boost clock above the 2475 MHz the spec assumes
  (62.6/58.3 ≈ 2.66 GHz implied). Treat MEASURED as the real ceiling.
- Gotcha: the venv must be on PATH (or activated) for `cpp_extension` to find ninja; env_check.py does this itself.
- Gotcha: after an apt NVIDIA driver upgrade, reboot before using the GPU ("Driver/library version mismatch").

## Conventions
- C++20 / CUDA (torch 2.14 headers require C++20), check every CUDA API call with a `CUDA_CHECK` macro; check `cudaGetLastError()` after launches.
- Handle sizes that are not multiples of the block/tile size in every kernel. TEST shapes must include odd sizes.
- Report performance as % of this GPU's peak, not absolute numbers alone.
- One commit per project part. Commit messages written by me.

## Current status
- Working on: project 01 (docs/curriculum.md still to be written)
- Done: setup (env check, peaks, GitHub repo)
- Note: shell exports an expired GH_TOKEN; use `env -u GH_TOKEN gh ...` until it's removed from shell rc.
