# GPU Kernel Advent

A self-paced series of CUDA and Triton kernel projects for ML workloads, in the style of Advent of Code.
Each project has a tiny hand-checkable case, a realistic case, and a "Part 2" twist. Every kernel is
checked against a PyTorch reference and reported as a % of this GPU's measured peak.

Hardware: NVIDIA RTX 4070 (Ada, sm_89, 12 GB). Project list: [docs/curriculum.md](docs/curriculum.md).

```bash
python3 -m venv .venv && .venv/bin/pip install torch numpy ninja --index-url https://download.pytorch.org/whl/cu130
.venv/bin/python harness/env_check.py          # versions, smoke tests, writes harness/peaks.py
.venv/bin/python harness/run.py 01 --part 1 --impl cuda
```
