"""Plot bench_size.cpp output. Usage: build/bench_size > build/bench_size.csv && python plot_size.py build/bench_size.csv"""
import csv
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from harness.peaks import MEASURED  # noqa: E402

L2_MIB = 36  # RTX 4070 L2 cache size

path = sys.argv[1]
rows = list(csv.DictReader(open(path)))
mib = [float(r["total_mib"]) or 3 * int(r["n"]) * 4 / 2**20 for r in rows]  # total bytes of a+b+c
us = [float(r["ms"]) * 1e3 for r in rows]
gbs = [float(r["gbs"]) for r in rows]

fig, (t_ax, bw_ax) = plt.subplots(2, 1, figsize=(7, 7), dpi=150, sharex=True)

t_ax.loglog(mib, us, marker="o")
t_ax.set_ylabel("time per kernel (µs)")
t_ax.set_title("p01 vector add vs array size (a+b+c), 256 threads/block")

bw_ax.semilogx(mib, gbs, marker="o", color="C1")
bw_ax.axhline(MEASURED["bandwidth_gbs"], color="gray", ls="--", label=f"DRAM peak {MEASURED['bandwidth_gbs']} GB/s")
bw_ax.set_ylabel("GB/s")
bw_ax.set_xlabel("total data moved per kernel (MiB)")
bw_ax.legend(loc="upper right")

for ax in (t_ax, bw_ax):
    ax.axvline(L2_MIB, color="red", ls=":", label="L2 = 36 MiB")
    ax.grid(alpha=0.3, which="both")
t_ax.legend(loc="upper left")

out = path.rsplit(".", 1)[0] + ".png"
fig.savefig(out, bbox_inches="tight")
print(out)
