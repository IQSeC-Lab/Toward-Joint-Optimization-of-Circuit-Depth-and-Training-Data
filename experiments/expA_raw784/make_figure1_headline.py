"""
make_figure1_headline.py
--------------------------
Generates Figure 1 for the paper: circuit size T*, test accuracy, and
generalization gap vs. training-set size N (mean +/- SD across 3 seeds).

Run this from inside the expA_raw784/ folder (the parent of expA_N2000/,
expA_N4000/, etc.) -- in Jupyter, just paste this into a cell, or run
`%run make_figure1_headline.py`.

Reads: expA_N{N}/run{1,2,3}/results/metrics.json
Writes: figure1_headline.pdf  (vector, for the paper)
        figure1_headline.png  (quick preview)
"""

import json
import os
import numpy as np
import matplotlib.pyplot as plt

# --- CONFIG ---
N_VALUES = [2000, 4000, 6000, 8000, 10000]
SEEDS = [1, 2, 3]
BASE_DIR = "."   # run from inside expA_raw784/, so expA_N2000/ etc. are here


def load_results():
    """Loads T, test accuracy, and generalization gap for every run,
    grouped by N. Skips (with a warning) any missing metrics.json."""
    data = {N: {"T": [], "acc": [], "gap": []} for N in N_VALUES}

    for N in N_VALUES:
        for seed in SEEDS:
            path = os.path.join(BASE_DIR, f"expA_N{N}", f"run{seed}",
                                 "results", "metrics.json")
            if not os.path.exists(path):
                print(f"[warning] missing: {path} -- skipping")
                continue
            with open(path) as f:
                d = json.load(f)
            data[N]["T"].append(d["T"])
            data[N]["acc"].append(d["test_metrics"]["accuracy"])
            data[N]["gap"].append(d["generalization_gap_accuracy"])

    return data


def mean_sd(values):
    values = np.array(values)
    mean = values.mean()
    sd = values.std(ddof=1) if len(values) > 1 else 0.0
    return mean, sd


def main():
    data = load_results()

    T_mean, T_sd = [], []
    acc_mean, acc_sd = [], []
    gap_mean, gap_sd = [], []

    for N in N_VALUES:
        m, s = mean_sd(data[N]["T"]); T_mean.append(m); T_sd.append(s)
        m, s = mean_sd(data[N]["acc"]); acc_mean.append(m); acc_sd.append(s)
        m, s = mean_sd(data[N]["gap"]); gap_mean.append(m); gap_sd.append(s)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].errorbar(N_VALUES, T_mean, yerr=T_sd, marker="o", capsize=4,
                      color="tab:purple")
    axes[0].set_xlabel("N")
    axes[0].set_ylabel(r"$T^*$ (final circuit size)")
    axes[0].set_title("Circuit size vs. N")

    axes[1].errorbar(N_VALUES, acc_mean, yerr=acc_sd, marker="o", capsize=4,
                      color="tab:blue")
    axes[1].set_xlabel("N")
    axes[1].set_ylabel("test accuracy")
    axes[1].set_title("Test accuracy vs. N")

    axes[2].errorbar(N_VALUES, gap_mean, yerr=gap_sd, marker="o", capsize=4,
                      color="tab:red")
    axes[2].set_xlabel("N")
    axes[2].set_ylabel("generalization gap")
    axes[2].set_title("Generalization gap vs. N")

    fig.tight_layout()
    fig.savefig("figure1_headline.pdf")   # vector, for the paper
    fig.savefig("figure1_headline.png", dpi=150)  # quick preview
    print("Saved figure1_headline.pdf and figure1_headline.png")

    plt.show()  # renders inline if running in Jupyter


if __name__ == "__main__":
    main()
