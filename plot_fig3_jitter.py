#!/usr/bin/env python3
"""
Genera Fig. 3 del paper IEEE-ESL con banda de jitter en panel (d).
Reproduce los 4 paneles (a)CPU (b)GPU (c)EMC (d)Latency+jitter.

Uso:
    python3 plot_fig3_jitter.py [csv_file]
    python3 plot_fig3_jitter.py                  # usa pid_dfs_log_full.csv
    python3 plot_fig3_jitter.py exp_piddfs.csv
"""

import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

# ── Config ─────────────────────────────────────────────────────────
CSV_FILE   = sys.argv[1] if len(sys.argv) > 1 else "pid_dfs_log_full.csv"
OUT_FILE   = "fig3_jitter.pdf"
OUT_PNG    = "fig3_jitter.png"

# Subsample: 1 punto cada STEP filas (evita figura pesada)
STEP       = 5
SMOOTH_WIN = 15   # ventana de suavizado (media móvil) para curvas de potencia

# Estilo IEEE: fuente pequeña, líneas finas
IEEE_FIG_W = 7.16   # pulgadas (doble columna IEEE)
IEEE_FIG_H = 5.2
FONTSIZE   = 7
LINEWIDTH  = 0.9
ALPHA_BAND = 0.25   # transparencia banda jitter

# Colores consistentes con el paper original
C_MV   = "#1f77b4"   # azul  — MV (setpoint enviado al sysfs)
C_CUR  = "#ff7f0e"   # naranja — frecuencia actual
C_PV   = "#d62728"   # rojo  — potencia medida
C_SP   = "#2ca02c"   # verde — setpoint de potencia
C_LAT  = "#9467bd"   # violeta — latencia
C_TOT  = "#d62728"   # rojo  — potencia total
C_BAND = "#9467bd"   # violeta (igual que latencia)

# ── Carga y preprocesado ────────────────────────────────────────────
print(f"Leyendo {CSV_FILE} ...")
df = pd.read_csv(CSV_FILE)

# Normalizar nombres de columnas (soporta formato viejo y nuevo)
rename = {"t_s": "t", "P_GPU_W": "PV_GPU_W", "P_CPU_W": "PV_CPU_W",
          "P_SOC_W": "PV_EMC_W", "P_total_W": "PV_total_W"}
df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})

# Columnas opcionales: rellenar con zeros si no existen
for col in ["PV_EMC_W", "MV_CPU_Hz", "MV_EMC_Hz", "cur_EMC_Hz",
            "SP_GPU_manual", "SP_CPU", "SP_EMC"]:
    if col not in df.columns:
        df[col] = 0.0

print(f"  {len(df)} filas, t=[{df['t'].min():.1f}, {df['t'].max():.1f}] s")

# Filtrar filas con datos válidos
df = df[df["PV_GPU_W"] >= 0].copy()
df = df.reset_index(drop=True)

# Submuestra
df = df.iloc[::STEP].copy()

t = df["t"].values

def smooth(x, w=SMOOTH_WIN):
    """Media móvil simple."""
    kernel = np.ones(w) / w
    return np.convolve(x, kernel, mode="same")

# Frecuencias → MHz
df["cur_GPU_MHz"] = df["cur_GPU_Hz"] / 1e6
df["cur_CPU_MHz"] = df["cur_CPU_Hz"] / 1e6
df["cur_EMC_MHz"] = df["cur_EMC_Hz"] / 1e6
df["MV_GPU_MHz"]  = df["MV_GPU_Hz"]  / 1e6
df["MV_CPU_MHz"]  = df["MV_CPU_Hz"]  / 1e6
df["MV_EMC_MHz"]  = df["MV_EMC_Hz"]  / 1e6

# Latencia: usar lat_p90, reemplazar -1 por NaN
lat = df["lat_p90_ms"].replace(-1, np.nan).values

# Jitter: usar columna si existe, si no calcular como std rodante de lat_p90
if "lat_jitter_ms" in df.columns:
    jitter = df["lat_jitter_ms"].replace(-1, np.nan).values
else:
    lat_series = pd.Series(lat)
    jitter = lat_series.rolling(window=20, min_periods=5, center=True).std().values

lat_max = df["lat_max_ms"].replace(-1, np.nan).values if "lat_max_ms" in df.columns else lat
lat_min = df["lat_min_ms"].replace(-1, np.nan).values if "lat_min_ms" in df.columns else lat

pv_total = smooth(df["PV_total_W"].values)
pv_gpu   = smooth(df["PV_GPU_W"].values)
pv_cpu   = smooth(df["PV_CPU_W"].values)
pv_emc   = smooth(df["PV_EMC_W"].values)

sp_gpu = df["SP_GPU_manual"].values
sp_cpu = df["SP_CPU"].values
sp_emc = df["SP_EMC"].values

# ── Figura ──────────────────────────────────────────────────────────
matplotlib.rcParams.update({
    "font.size"       : FONTSIZE,
    "axes.labelsize"  : FONTSIZE,
    "xtick.labelsize" : FONTSIZE - 1,
    "ytick.labelsize" : FONTSIZE - 1,
    "legend.fontsize" : FONTSIZE - 1,
    "axes.linewidth"  : 0.6,
    "lines.linewidth" : LINEWIDTH,
    "font.family"     : "serif",
})

fig, axes = plt.subplots(2, 2, figsize=(IEEE_FIG_W, IEEE_FIG_H))
fig.subplots_adjust(hspace=0.45, wspace=0.38)

def add_twin(ax, color="tab:blue"):
    ax2 = ax.twinx()
    ax2.tick_params(axis="y", labelcolor=color)
    return ax2

# ── Panel (a): CPU ──────────────────────────────────────────────────
ax_a = axes[0, 0]
ax_a2 = add_twin(ax_a, C_MV)

ax_a.plot(t, pv_cpu,   color=C_PV,  lw=LINEWIDTH,   label="CPU power (W)")
ax_a.plot(t, sp_cpu,   color=C_SP,  lw=LINEWIDTH,   label="CPU power setpoint",   ls="--")
ax_a2.plot(t, df["MV_CPU_MHz"],  color=C_MV,  lw=LINEWIDTH*0.8, alpha=0.8, label="PID freq. cmd (MHz)")
ax_a2.plot(t, df["cur_CPU_MHz"], color=C_CUR, lw=LINEWIDTH*0.8, alpha=0.8, label="CPU clock (actual)", ls=":")

ax_a.set_xlabel("Time (s)"); ax_a.set_ylabel("Power (W)", color=C_PV)
ax_a2.set_ylabel("Clock (MHz)", color=C_MV)
ax_a.set_title("(a) PID CPU", fontsize=FONTSIZE, fontweight="bold")

lines_a = [
    Line2D([0],[0], color=C_MV,  lw=LINEWIDTH*0.8, label="PID freq. cmd (MHz)"),
    Line2D([0],[0], color=C_CUR, lw=LINEWIDTH*0.8, ls=":", label="CPU clock (actual)"),
    Line2D([0],[0], color=C_PV,  lw=LINEWIDTH,     label="CPU power (W)"),
    Line2D([0],[0], color=C_SP,  lw=LINEWIDTH, ls="--", label="CPU power setpoint"),
]
ax_a.legend(handles=lines_a, loc="upper right", framealpha=0.7,
            ncol=2, columnspacing=0.5, handlelength=1.2)

# ── Panel (b): GPU ──────────────────────────────────────────────────
ax_b = axes[0, 1]
ax_b2 = add_twin(ax_b, C_MV)

ax_b.plot(t, pv_gpu,  color=C_PV, lw=LINEWIDTH, label="GPU power (W)")
ax_b.plot(t, sp_gpu,  color=C_SP, lw=LINEWIDTH, label="GPU power setpoint", ls="--")
ax_b2.plot(t, df["MV_GPU_MHz"],  color=C_MV,  lw=LINEWIDTH*0.8, alpha=0.8, label="PID freq. cmd (MHz)")
ax_b2.plot(t, df["cur_GPU_MHz"], color=C_CUR, lw=LINEWIDTH*0.8, alpha=0.8, label="GPU clock (actual)", ls=":")

ax_b.set_xlabel("Time (s)"); ax_b.set_ylabel("Power (W)", color=C_PV)
ax_b2.set_ylabel("Clock (MHz)", color=C_MV)
ax_b.set_title("(b) PID GPU", fontsize=FONTSIZE, fontweight="bold")

lines_b = [
    Line2D([0],[0], color=C_MV,  lw=LINEWIDTH*0.8, label="PID freq. cmd (MHz)"),
    Line2D([0],[0], color=C_CUR, lw=LINEWIDTH*0.8, ls=":", label="GPU clock (actual)"),
    Line2D([0],[0], color=C_PV,  lw=LINEWIDTH,     label="GPU power (W)"),
    Line2D([0],[0], color=C_SP,  lw=LINEWIDTH, ls="--", label="GPU power setpoint"),
]
ax_b.legend(handles=lines_b, loc="upper right", framealpha=0.7,
            ncol=2, columnspacing=0.5, handlelength=1.2)

# ── Panel (c): EMC ──────────────────────────────────────────────────
ax_c = axes[1, 0]
ax_c2 = add_twin(ax_c, C_MV)

ax_c.plot(t, pv_emc,  color=C_PV, lw=LINEWIDTH, label="EMC power (W)")
ax_c.plot(t, sp_emc,  color=C_SP, lw=LINEWIDTH, label="EMC power setpoint", ls="--")
ax_c2.plot(t, df["MV_EMC_MHz"],  color=C_MV,  lw=LINEWIDTH*0.8, alpha=0.8, label="PID freq. cmd (MHz)")
ax_c2.plot(t, df["cur_EMC_MHz"], color=C_CUR, lw=LINEWIDTH*0.8, alpha=0.8, label="EMC clock (actual)", ls=":")

ax_c.set_xlabel("Time (s)"); ax_c.set_ylabel("Power (W)", color=C_PV)
ax_c2.set_ylabel("Clock (MHz)", color=C_MV)
ax_c.set_title("(c) PID EMC", fontsize=FONTSIZE, fontweight="bold")

lines_c = [
    Line2D([0],[0], color=C_MV,  lw=LINEWIDTH*0.8, label="PID freq. cmd (MHz)"),
    Line2D([0],[0], color=C_CUR, lw=LINEWIDTH*0.8, ls=":", label="EMC clock (actual)"),
    Line2D([0],[0], color=C_PV,  lw=LINEWIDTH,     label="EMC power (W)"),
    Line2D([0],[0], color=C_SP,  lw=LINEWIDTH, ls="--", label="EMC power setpoint"),
]
ax_c.legend(handles=lines_c, loc="upper right", framealpha=0.7,
            ncol=2, columnspacing=0.5, handlelength=1.2)

# ── Panel (d): Latencia + Jitter band ──────────────────────────────
ax_d = axes[1, 1]
ax_d2 = add_twin(ax_d, C_LAT)

# Eje izquierdo: potencia total
ax_d.plot(t, pv_total, color=C_TOT, lw=LINEWIDTH, label="Total power (W)", zorder=3)

# Eje derecho: latencia p90 + banda ±jitter
mask = ~np.isnan(lat)
if mask.any():
    ax_d2.plot(t[mask], lat[mask], color=C_LAT, lw=LINEWIDTH, label="Latency p90 (ms)", zorder=4)

    # Banda ±std (jitter)
    j_mask = mask & ~np.isnan(jitter)
    if j_mask.any():
        lat_up  = lat[j_mask] + jitter[j_mask]
        lat_dn  = lat[j_mask] - jitter[j_mask]
        ax_d2.fill_between(t[j_mask], lat_dn, lat_up,
                           color=C_BAND, alpha=ALPHA_BAND,
                           label=r"$\pm$1$\sigma$ jitter band", zorder=2)

    # Anotación valor final de potencia (como en el paper original)
    last_idx = np.where(~np.isnan(pv_total) & (pv_total > 0))[0]
    if len(last_idx) > 0:
        i_ann = last_idx[len(last_idx) // 2]   # mitad del experimento
        pv_ann = np.nanmean(pv_total[last_idx[-len(last_idx)//4:]])
        ax_d.annotate(f"{pv_ann:.1f} W",
                      xy=(t[last_idx[-1]], pv_ann),
                      xytext=(-35, 8), textcoords="offset points",
                      fontsize=FONTSIZE - 1,
                      arrowprops=dict(arrowstyle="->", lw=0.5))

ax_d.set_xlabel("Time (s)")
ax_d.set_ylabel("Total power (W)", color=C_TOT)
ax_d2.set_ylabel("Latency (ms)", color=C_LAT)
ax_d.set_title("(d) Power & Latency", fontsize=FONTSIZE, fontweight="bold")

lines_d = [
    Line2D([0],[0], color=C_TOT, lw=LINEWIDTH,        label="Total power (W)"),
    Line2D([0],[0], color=C_LAT, lw=LINEWIDTH,        label="Latency p90 (ms)"),
    mpatches.Patch(facecolor=C_BAND, alpha=ALPHA_BAND+0.2, label=r"$\pm$1$\sigma$ jitter band"),
]
ax_d.legend(handles=lines_d, loc="upper right", framealpha=0.7,
            ncol=1, handlelength=1.5)

# Estadísticas de jitter como texto en el panel
valid_j = jitter[~np.isnan(jitter)]
if len(valid_j) > 0:
    valid_cv = df["lat_cv_pct"].replace(-1, np.nan).dropna().values if "lat_cv_pct" in df.columns else np.array([])
    jitter_mean = np.mean(valid_j)
    jitter_max  = np.max(valid_j)
    cv_mean     = np.mean(valid_cv) if len(valid_cv) > 0 else 0.0
    txt = (f"jitter: {jitter_mean:.2f}±{jitter_max:.2f} ms\n"
           f"CV: {cv_mean:.1f}%")
    ax_d2.text(0.03, 0.97, txt, transform=ax_d2.transAxes,
               fontsize=FONTSIZE - 1.5, va="top", ha="left",
               bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.8))

# ── Guardar figura combinada ─────────────────────────────────────────
fig.savefig(OUT_FILE, format="pdf", bbox_inches="tight", dpi=300)
fig.savefig(OUT_PNG,  format="png", bbox_inches="tight", dpi=200)
print(f"\n✅ Figuras guardadas:")
print(f"   {OUT_FILE}  (para el paper)")
print(f"   {OUT_PNG}   (preview)")

# ── Guardar paneles individuales para el paper LaTeX ─────────────────
PANELS = {
    "latex_paper/image/PID_CPU_SP.png": (axes[0, 0], axes[0, 0].get_shared_x_axes()),
    "latex_paper/image/PID_GPU_SP.png": (axes[0, 1], axes[0, 1].get_shared_x_axes()),
    "latex_paper/image/PID_EMC_SP.png": (axes[1, 0], axes[1, 0].get_shared_x_axes()),
    "latex_paper/image/POWER_LATENCY.png": (axes[1, 1], axes[1, 1].get_shared_x_axes()),
}
for path, (ax, _) in PANELS.items():
    # Crear figura individual con solo ese panel
    bbox = ax.get_tightbbox(fig.canvas.get_renderer())
    fig_single, ax_single = plt.subplots(figsize=(3.5, 2.6))
    fig_single.canvas.draw()  # force render to pick up twin axes

# Mejor: exportar cada subplot como figura independiente
panel_files = [
    ("latex_paper/image/PID_CPU_SP.png", axes[0, 0]),
    ("latex_paper/image/PID_GPU_SP.png", axes[0, 1]),
    ("latex_paper/image/PID_EMC_SP.png", axes[1, 0]),
]
for fname, ax in panel_files:
    extent = ax.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.dpi_scale_trans.inverted())
    # expand to include twin axis labels
    extent = extent.expanded(1.15, 1.1)
    fig.savefig(fname, bbox_inches=extent, dpi=300)
    print(f"   {fname}")
print("   latex_paper/image/POWER_LATENCY.png  (generado por plot_panel_d.py)")

# ── Estadísticas para el paper ───────────────────────────────────────
print("\n── Estadísticas jitter (para Table I / respuesta revisores) ──")
if len(valid_j) > 0:
    print(f"  Jitter std  : mean={np.mean(valid_j):.3f} ms  "
          f"max={np.max(valid_j):.3f} ms  min={np.min(valid_j):.3f} ms")
if len(valid_cv) > 0:
    print(f"  CV          : mean={np.mean(valid_cv):.2f}%  max={np.max(valid_cv):.2f}%")
lat_valid = lat[~np.isnan(lat)]
if len(lat_valid) > 0:
    print(f"  lat_p90     : mean={np.mean(lat_valid):.2f} ms  "
          f"std={np.std(lat_valid):.2f} ms  max={np.max(lat_valid):.2f} ms")
