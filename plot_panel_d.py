#!/usr/bin/env python3
"""Genera panel (d) — PID Latency + banda jitter — para reemplazar POWER_LATENCY.png"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

CSV     = "pid_dfs_log_full.csv"
OUT_PNG = "latex_paper/image/POWER_LATENCY.png"
OUT_PDF = "latex_paper/image/POWER_LATENCY.pdf"
STEP    = 5
SMOOTH  = 15

matplotlib.rcParams.update({
    "font.size": 9, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 7.5, "axes.linewidth": 0.7,
    "lines.linewidth": 1.0, "font.family": "serif",
})

df = pd.read_csv(CSV)
df = df[df["PV_GPU_W"] >= 0].iloc[::STEP].copy()
t  = df["t"].values

def smooth(x, w=SMOOTH):
    return np.convolve(x, np.ones(w)/w, mode="same")

pv_total = smooth(df["PV_total_W"].values)
lat    = df["lat_p90_ms"].replace(-1, np.nan).values
if "lat_jitter_ms" in df.columns:
    jitter = df["lat_jitter_ms"].replace(-1, np.nan).values
else:
    jitter = pd.Series(lat).rolling(window=20, min_periods=5, center=True).std().values

fig, ax = plt.subplots(figsize=(3.5, 2.6))
ax2 = ax.twinx()

# Eje izquierdo: potencia total
l1, = ax.plot(t, pv_total, color="#d62728", lw=1.0, label="Total power (W)", zorder=3)

# Eje derecho: latencia p90 + banda ±jitter
mask  = ~np.isnan(lat)
jmask = mask & ~np.isnan(jitter)

l2, = ax2.plot(t[mask], lat[mask], color="#9467bd", lw=1.0, label="Latency p90 (ms)", zorder=4)

if jmask.any():
    ax2.fill_between(t[jmask],
                     lat[jmask] - jitter[jmask],
                     lat[jmask] + jitter[jmask],
                     color="#9467bd", alpha=0.22, zorder=2,
                     label=r"$\pm$1$\sigma$ jitter band")

# Anotación valor steady-state de potencia
last = np.where(~np.isnan(pv_total) & (pv_total > 0))[0]
if len(last) > 20:
    ss_val = np.nanmean(pv_total[last[-len(last)//4:]])
    ax.annotate(f"{ss_val:.1f}",
                xy=(t[last[-1]], ss_val),
                xytext=(-28, 6), textcoords="offset points",
                fontsize=7.5,
                arrowprops=dict(arrowstyle="->", lw=0.5))

# Estadísticas jitter como texto inset
valid_j  = jitter[~np.isnan(jitter)]
valid_cv = df["lat_cv_pct"].replace(-1, np.nan).dropna().values if "lat_cv_pct" in df.columns else np.array([])
if len(valid_j) > 0:
    txt = (f"jitter$_{{\\sigma}}$={np.mean(valid_j):.2f} ms\n"
           f"CV={np.mean(valid_cv):.1f}%" if len(valid_cv) else
           f"jitter$_{{\\sigma}}$={np.mean(valid_j):.2f} ms")
    ax2.text(0.03, 0.97, txt, transform=ax2.transAxes,
             fontsize=7, va="top", ha="left",
             bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="gray", alpha=0.85))

ax.set_xlabel("Time (s)")
ax.set_ylabel("Total power (W)", color="#d62728")
ax2.set_ylabel("Latency (ms)",   color="#9467bd")
ax.tick_params(axis="y", labelcolor="#d62728")
ax2.tick_params(axis="y", labelcolor="#9467bd")

legend_handles = [
    l1,
    l2,
    mpatches.Patch(facecolor="#9467bd", alpha=0.35, label=r"$\pm$1$\sigma$ jitter band"),
]
ax.legend(handles=legend_handles, loc="upper right",
          framealpha=0.8, ncol=1, handlelength=1.4)

fig.tight_layout()
fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
fig.savefig(OUT_PDF, bbox_inches="tight")
print(f"✅ {OUT_PNG}")
print(f"✅ {OUT_PDF}")

if len(valid_j) > 0:
    lat_valid = lat[~np.isnan(lat)]
    print(f"\nEstadísticas para Table I:")
    print(f"  YOLO jitter (std) : {np.mean(valid_j):.3f} ms  (max {np.max(valid_j):.3f} ms)")
    print(f"  CV                : {np.mean(valid_cv):.1f}%")
    print(f"  lat_p90 mean      : {np.mean(lat_valid):.2f} ms")
