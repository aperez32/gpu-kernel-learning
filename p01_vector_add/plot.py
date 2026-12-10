"""Plot bench.cpp output. Usage: build/bench > build/bench.csv && python plot.py build/bench.csv"""
import csv
import sys

import matplotlib

matplotlib.use("Agg")  # no display: write a PNG
import matplotlib.pyplot as plt

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
from harness.peaks import MEASURED  # noqa: E402

path = sys.argv[1]
rows = list(csv.DictReader(open(path)))
threads = [int(r["threads"]) for r in rows]
gbs = [float(r["gbs"]) for r in rows]

fig, ax = plt.subplots(figsize=(6, 4), dpi=150)
ax.plot(threads, gbs, marker="o")
ax.axhline(MEASURED["bandwidth_gbs"], color="gray", ls="--", label=f"measured peak {MEASURED['bandwidth_gbs']} GB/s")
ax.set_xscale("log", base=2)
ax.set_xticks(threads, [str(t) for t in threads])
ax.set_ylim(0, MEASURED["bandwidth_gbs"] * 1.1)
ax.set_xlabel("threads per block")
ax.set_ylabel("GB/s")
ax.set_title("p01 vector add, n = 2^26 fp32")
ax.legend(loc="lower right")
ax.grid(alpha=0.3)
out = path.rsplit(".", 1)[0] + ".png"
fig.savefig(out, bbox_inches="tight")
print(out)
