#!/usr/bin/env python3
"""analyze.py -- turn results/timings.csv into tables and plots.
usage: python3 analyze.py [results/timings.csv]   (needs pandas, matplotlib: pip install pandas matplotlib)
Rep 0 of every run is dropped (warm-up); medians over the remaining reps.
Outputs: results/summary.csv, results/speedup_<graph>.png, results/breakdown_<graph>.png"""
import sys, os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

path = sys.argv[1] if len(sys.argv) > 1 else "results/timings.csv"
out = os.path.dirname(path) or "."
d = pd.read_csv(path)
ph = ["t_P", "t_attr", "t_build", "t_com", "t_walk"]
d = d[d.rep > 0] if d.rep.max() > 0 else d
g = d.groupby(["graph", "backend", "threads", "L"])[ph].median()
g["total"] = g[ph].sum(axis=1)
g = g.reset_index()

# speedup of every row against the sequential binary (same graph and L)
seq = g[g.backend == "seq"].set_index(["graph", "L"])
def sp(row, col):
    try: return seq.loc[(row.graph, row.L), col] / row[col]
    except KeyError: return float("nan")
for c in ph + ["total"]:
    g["sp_" + c] = g.apply(lambda r: sp(r, c), axis=1)
g.round(5).to_csv(os.path.join(out, "summary.csv"), index=False)

pd.set_option("display.width", 200)
print(g[["graph", "backend", "threads", "L", "t_P", "t_attr", "t_build", "t_com", "t_walk", "total", "sp_total"]].round(4).to_string(index=False))

colors = {"omp": "tab:blue", "pthreads": "tab:orange", "cilk": "tab:green"}
for gr, sub in g.groupby("graph"):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    mx = sub.threads.max()
    ax[0].plot([1, mx], [1, mx], "k--", lw=1, label="ideal")
    for b, c in colors.items():
        s = sub[sub.backend == b].sort_values("threads")
        if len(s): ax[0].plot(s.threads, s.sp_total, "o-", color=c, label=b)
    ax[0].set_xlabel("threads"); ax[0].set_ylabel("speedup vs sequential (total)"); ax[0].set_title(gr); ax[0].legend(); ax[0].grid(alpha=.3)
    for b, c in colors.items():
        for p, mk in zip(["t_P", "t_attr", "t_walk"], ["o", "s", "^"]):
            s = sub[sub.backend == b].sort_values("threads")
            if b == "omp" and len(s): ax[1].plot(s.threads, s["sp_" + p], mk + "-", label=p[2:])
    ax[1].plot([1, mx], [1, mx], "k--", lw=1)
    ax[1].set_xlabel("threads"); ax[1].set_ylabel("speedup per phase (OpenMP)"); ax[1].legend(); ax[1].grid(alpha=.3)
    plt.tight_layout(); plt.savefig(os.path.join(out, f"speedup_{gr}.png"), dpi=150); plt.close()

    fig, ax = plt.subplots(figsize=(7, 4))
    s = sub[sub.backend == "omp"].sort_values("threads")
    lab = ["seq"] + [f"omp {t}" for t in s.threads]
    rows = [seq.loc[(gr, sub.L.iloc[0])]] if (gr, sub.L.iloc[0]) in seq.index else []
    bottom = [0] * (len(s) + len(rows))
    for p in ph:
        vals = [r[p] for r in rows] + list(s[p])
        ax.bar(lab[:len(vals)], vals, bottom=bottom[:len(vals)], label=p[2:])
        bottom = [b + v for b, v in zip(bottom, vals)] + bottom[len(vals):]
    ax.set_ylabel("seconds"); ax.set_title(gr + ": time per phase"); ax.legend()
    plt.tight_layout(); plt.savefig(os.path.join(out, f"breakdown_{gr}.png"), dpi=150); plt.close()
print("wrote", out + "/summary.csv and plots")
