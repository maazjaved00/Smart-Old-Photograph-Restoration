import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("results/controlled.csv")
v = df.pivot(index="file", columns="method", values="PSNR")
v = v.sort_values("Input")
fig, ax = plt.subplots(figsize=(10, 3.3), layout="constrained")
x = range(1, len(v) + 1)
ax.vlines(x, v.Input, v.Patina, color="#a6c3bb")
for label, color in [("Input", "#a44422"), ("Patina", "#14524c")]:
    ax.scatter(x, v[label], color=color, label=label, s=22)
ax.set(xlabel="Photographs ordered by input PSNR", ylabel="PSNR (dB)")
ax.spines[["right", "top"]].set_visible(False)
ax.legend(ncol=2)
fig.savefig("results/psnr.png", dpi=180)
