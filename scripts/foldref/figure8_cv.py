# -*- coding: utf-8 -*-
"""Figure 8: cross-validation accuracy by acquisition session and pooled confusion matrix (from run_foldref.py, stage cv)."""
import sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
PRED_CSV = r"C:\1. Tukadi_ITS\hasil_referensi_fold\cv_foldref_predictions.csv"
OUT_PNG = r"C:\1. Tukadi_ITS\hasil_referensi_fold\figure8_cv.png"
if len(sys.argv) == 3: PRED_CSV, OUT_PNG = sys.argv[1:]
cv = pd.read_csv(PRED_CSV)
sa = cv.groupby("session").apply(lambda g: 100 * (g.true == g.pred).mean()).values
cm = np.array([[((cv.true == i) & (cv.pred == j)).sum() for j in (0, 1)] for i in (0, 1)])
print("session accuracy", np.round(sa, 2), "CM", cm.tolist())
fig = plt.figure(figsize=(18.5, 7.3))
ax = fig.add_axes([0.062, 0.165, 0.395, 0.67]); x = np.arange(len(sa)); mu = sa.mean()
ax.bar(x, sa, 0.7, color="#3383b3", edgecolor="#1f5f88", zorder=3)
for xi, v in zip(x, sa):
    ax.text(xi, (mu + 0.45) if abs(v - mu) < 1.0 else v + 0.35, f"{v:.1f}", ha="center", va="bottom", fontsize=13, fontweight="bold", zorder=5)
ax.axhline(mu, color="#d84b00", lw=3, zorder=4)
ax.text(len(sa) - 0.45, mu + 0.3, f"Mean {mu:.2f}%", color="#c44300", ha="right", va="bottom", fontsize=13, fontweight="bold")
ax.set_ylim(70, 90); ax.set_xticks(x); ax.set_xticklabels([f"T{i + 1}" for i in x], fontsize=14); ax.tick_params(axis="y", labelsize=14, length=0)
ax.grid(axis="y", color="#e5e5e5", zorder=0); [ax.spines[s].set_visible(False) for s in ["top", "right"]]
ax.set_xlabel("Acquisition session", fontsize=16, fontweight="bold")
fig.text(0.062, 0.935, "Original-frame accuracy by acquisition session", fontsize=17, fontweight="bold")
b = fig.add_axes([0.6, 0.145, 0.24, 0.6])
b.imshow(cm, cmap=LinearSegmentedColormap.from_list("b", ["#c9d9f0", "#2f6cc9"]), vmin=100, vmax=650)
for i in range(2):
    for j in range(2): b.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=24, fontweight="bold", color="white" if cm[i, j] > 350 else "black")
b.set_xticks([0, 1]); b.set_xticklabels(["Clean air", "HFC"], fontsize=14); b.set_yticks([0, 1]); b.set_yticklabels(["Clean air", "HFC"], fontsize=14)
b.tick_params(length=0); [s.set_visible(False) for s in b.spines.values()]
b.set_xlabel("Predicted class", fontsize=16, fontweight="bold"); b.set_title("Pooled source-level predictions", fontsize=17, fontweight="bold", pad=22)
fig.savefig(OUT_PNG, dpi=300); print("Tersimpan:", OUT_PNG)
