"""Draws assets/figure.png from assets/results.json."""
import json
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

res = json.loads(Path("assets/results.json").read_text())

fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))

ax = axes[0]
track = res["exp3_track"]
t = np.arange(len(track["true"]))
ax.plot(t, track["true"], color="0.2", lw=1.6, label="true state")
ax.plot(t, track["pf"], color="#1f77b4", lw=1.2, alpha=0.9, label="particle filter")
ax.plot(t, track["ekf"], color="#d62728", lw=1.2, alpha=0.75, label="EKF")
ax.set_xlabel("time step")
ax.set_ylabel("state")
ax.set_title("Tracking the Kitagawa model")
ax.legend(frameon=False, fontsize=8)
ax.spines[["top", "right"]].set_visible(False)

ax = axes[1]
ess = res["exp3_ess"]
ax.plot(t, np.array(ess) / 2000, color="#2ca02c", lw=1.2)
ax.axhline(0.5, color="0.5", lw=0.8, ls="--")
ax.set_xlabel("time step")
ax.set_ylabel("ESS / N")
ax.set_title("Effective sample size (N = 2000)")
ax.spines[["top", "right"]].set_visible(False)

ax = axes[2]
sweep = res["exp1_n_sweep"]
ns = [int(k) for k in sweep.keys()]
vals = [sweep[str(n)] for n in ns]
ax.semilogx(ns, vals, marker="o", color="#1f77b4")
ax.set_xticks(ns)
ax.set_xticklabels([str(n) for n in ns])
ax.minorticks_off()
ax.set_xlabel("particles")
ax.set_ylabel("test RMSE")
ax.set_title("Particle count (20 seeds)")
ax.spines[["top", "right"]].set_visible(False)

fig.tight_layout()
fig.savefig("assets/figure.png", dpi=150)
print("figure saved")
