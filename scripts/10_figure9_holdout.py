# -*- coding: utf-8 -*-
"""Gambar 9: confusion matrix dan metrik per kelas holdout (dari keluaran skrip 09)."""
import os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

PRED_CSV = r"C:\1. Tukadi_ITS\hasil_referensi_dev\holdout_predictions_devonly_reference.csv"
OUT_PNG = r"C:\1. Tukadi_ITS\hasil_referensi_dev\figure9_holdout.png"
if len(sys.argv) == 3: PRED_CSV, OUT_PNG = sys.argv[1:]

d = pd.read_csv(PRED_CSV)
cm = np.array([[((d.true == i) & (d.pred == j)).sum() for j in (0, 1)] for i in (0, 1)])
prec = [100 * cm[k, k] / cm[:, k].sum() for k in (0, 1)]
rec = [100 * cm[k, k] / cm[k, :].sum() for k in (0, 1)]
f1 = [2 * p * r / (p + r) for p, r in zip(prec, rec)]
print("CM", cm.tolist(), "precision", np.round(prec, 2), "recall", np.round(rec, 2), "F1", np.round(f1, 2))

fig = plt.figure(figsize=(10, 4.3))
ax = fig.add_axes([0.13, 0.2, 0.27, 0.62])
ax.imshow(cm, cmap=LinearSegmentedColormap.from_list("b", ["#c9d9f0", "#2f6cc9"]), vmin=0, vmax=cm.sum() / 2)
for i in range(2):
    for j in range(2):
        ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=24, fontweight="bold",
                color="white" if cm[i, j] > cm.sum() / 4 else "black")
ax.set_xticks([0, 1]); ax.set_xticklabels(["Clean air", "HFC"], fontsize=14)
ax.set_yticks([0, 1]); ax.set_yticklabels(["Clean air", "HFC"], fontsize=14)
ax.set_xlabel("Predicted class", fontsize=15, fontweight="bold"); ax.set_title("Confusion matrix", fontsize=19, fontweight="bold")
for s in ax.spines.values(): s.set_visible(False)
ax.tick_params(length=0); ax.axhline(0.5, color="white", lw=2); ax.axvline(0.5, color="white", lw=2)
b = fig.add_axes([0.555, 0.25, 0.405, 0.58]); x = np.arange(2); w = 0.22
for k, (v, c, l) in enumerate([(prec, "#3a7ebf", "Precision"), (rec, "#4caf50", "Recall"), (f1, "#ff8c00", "F1-score")]):
    b.bar(x + (k - 1) * w * 1.1, v, w, color=c, label=l, zorder=3)
b.set_ylim(0, 100); b.set_yticks([0, 25, 50, 75, 100]); b.set_xticks(x); b.set_xticklabels(["Clean air", "HFC"], fontsize=13)
b.grid(axis="y", color="#dddddd", zorder=0)
for s in ["top", "right", "left"]: b.spines[s].set_visible(False)
b.set_title("Per-class metrics", fontsize=14, fontweight="bold")
b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False, fontsize=11)
fig.savefig(OUT_PNG, dpi=300); print("Tersimpan:", OUT_PNG)
