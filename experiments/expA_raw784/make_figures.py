#!/usr/bin/env python3
"""High-resolution Figure 1 (a-d) for the SaTQML paper.

Usage
  python make_figures.py                      # panels a-c from the paper's Table 1 (no data needed)
  python make_figures.py --data PATH          # all four panels from your per-run results
  python make_figures.py --data PATH --dpi 600 --out figs --formats pdf png svg

PATH may be an experiment folder (expA_N*/run*/results/metrics.json is read directly), a .zip of it,
 a CSV, or a JSON file.
Each run needs: N, T* (circuit size), test accuracy, generalization gap, and (for panel d) B_K.
Column / key names are matched loosely (see ALIASES). Add your own names there if a field is missed.
"""
import argparse, glob, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# ---------------- paper Table 1 (mean, SD over 3 seeds) : used when no --data is given
TABLE1 = {  # N: (T*, T* sd, acc, acc sd, gap, gap sd)
    2000:  (22.67, 9.07, 0.892, 0.028, 0.0089, 0.0047),
    4000:  (16.33, 2.52, 0.841, 0.008, 0.0141, 0.0123),
    6000:  (20.67, 4.73, 0.892, 0.027, 0.0045, 0.0028),
    8000:  (18.00, 1.00, 0.882, 0.001, 0.0048, 0.0024),
    10000: (22.67, 8.96, 0.874, 0.022, 0.0128, 0.0101),
}
ALIASES = {
    "N":    ["n", "n_train", "ntrain", "train_size", "n_samples", "num_train", "training_size"],
    "seed": ["seed", "run", "rep", "trial"],
    "T":    ["t", "t_star", "tstar", "t*", "t", "circuit_size", "n_gates", "num_gates", "depth", "gates"],
    "acc":  ["test_metrics.accuracy", "test_acc", "test_accuracy", "acc", "accuracy", "test_acc_final"],
    "gap":  ["generalization_gap_accuracy", "gen_gap", "generalization_gap", "gap", "empirical_gap", "generalization_error"],
    "B":    ["b_k_full_theorem3", "b_k", "bk", "bound", "caro_bound", "bound_full", "full_bound", "theorem3_bound", "b_full"],
    "ok":   ["caro_theorem3_applicable"],
    "K":    ["k", "k_eff", "k_gates", "num_k", "n_k"],
}

# ---------------- loading
def _norm(s): return str(s).strip().lower().replace(" ", "_").replace("-", "_")
def _flatten(d, pre=""):
    out = {}
    for k, v in d.items():
        key = f"{pre}{k}"
        if isinstance(v, dict): out.update(_flatten(v, key + "."))
        elif isinstance(v, (int, float, str, bool)) or v is None: out[key] = v
    return out
def _pick(rec, name):
    low = {_norm(k).split(".")[-1]: v for k, v in rec.items()}
    low.update({_norm(k): v for k, v in rec.items()})          # full dotted paths win (train_metrics.accuracy vs test_metrics.accuracy)
    for a in ALIASES[name]:
        if a in low and low[a] not in (None, ""):
            try: return float(low[a])
            except (TypeError, ValueError): pass
    sub = {"B": "bound", "gap": "gap", "acc": "acc"}.get(name) if name not in rec else None   # fallback: any key containing the word
    if sub:
        for k, v in low.items():
            if sub in k and v not in (None, ""):
                try: return float(v)
                except (TypeError, ValueError): pass
    return np.nan
def _ansatz_len(folder):
    f = os.path.join(folder, "ansatz.json")
    try:
        j = json.load(open(f))
        if isinstance(j, list): return float(len(j))
        for k in ("gates", "ansatz", "ops", "operations", "circuit"):
            if isinstance(j.get(k), list): return float(len(j[k]))
    except Exception: pass
    return np.nan
def load_runs(path, show_keys=False):
    import re, tempfile, zipfile
    if path.lower().endswith(".zip"):
        tmp = tempfile.mkdtemp(); zipfile.ZipFile(path).extractall(tmp); path = tmp
    recs = []
    if os.path.isdir(path) and glob.glob(os.path.join(path, "**", "metrics.json"), recursive=True):
        for f in sorted(glob.glob(os.path.join(path, "**", "metrics.json"), recursive=True)):   # expA_N<N>/run<k>/results/metrics.json
            try: r = _flatten(json.load(open(f)))
            except Exception as e: print(f"skip {f}: {e}", file=sys.stderr); continue
            m = re.search(r"[Nn](\d{3,6})", f.replace("\\", "/").split("expA")[-1]) or re.search(r"[Nn](\d{3,6})", f)
            if "N" not in {_norm(k) for k in r} and m: r["N"] = float(m.group(1))
            ms = re.search(r"run[_-]?(\d+)", f)
            if ms and not any(_norm(k) in ("seed", "run") for k in r): r["seed"] = float(ms.group(1))
            r["_ansatz_len"] = _ansatz_len(os.path.dirname(f)); r["_file"] = f
            recs.append(r)
        if show_keys and recs: print("keys in first metrics.json:", [k for k in recs[0] if not k.startswith("_")])
    else:
        files = [path] if os.path.isfile(path) else sorted(glob.glob(os.path.join(path, "**", "*.json"), recursive=True) +
                                                           glob.glob(os.path.join(path, "**", "*.csv"), recursive=True))
        for f in files:
            try:
                if f.endswith(".csv"):
                    import pandas as pd
                    recs += pd.read_csv(f).to_dict("records")
                else:
                    j = json.load(open(f))
                    items = j if isinstance(j, list) else (j.get("runs") or j.get("results") or [j])
                    recs += [_flatten(r) for r in items if isinstance(r, dict)]
            except Exception as e:
                print(f"skip {f}: {e}", file=sys.stderr)
    runs = []
    for r in recs:
        row = {k: _pick(r, k) for k in ALIASES}
        if np.isnan(row["T"]) and not np.isnan(r.get("_ansatz_len", np.nan)): row["T"] = r["_ansatz_len"]
        if not np.isnan(row["N"]) and not np.isnan(row["T"]): runs.append(row)
        elif show_keys: print("incomplete run:", {k: row[k] for k in row}, r.get("_file", ""))
    print(f"loaded {len(runs)} runs of {len(recs)} records")
    if not runs: sys.exit("no usable runs: run with --show-keys and add your key names to ALIASES")
    return runs

# ---------------- style (matches the paper: serif, light grid, open top/right)
def style(base):
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Calibri", "Carlito", "DejaVu Sans"],
        "mathtext.fontset": "custom", "mathtext.rm": "sans", "mathtext.it": "sans:italic", "mathtext.bf": "sans:bold",
        "font.size": base, "axes.titlesize": base * 1.1, "axes.labelsize": base, "xtick.labelsize": base * .9,
        "ytick.labelsize": base * .9, "legend.fontsize": base * .85, "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 1.1, "axes.grid": True, "grid.alpha": .25, "grid.linewidth": .6, "axes.axisbelow": True,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"})

def bars(ax, Ns, mean, sd, color, title, ylabel, ylim=None, fmt=None):
    x = np.arange(len(Ns))
    ax.bar(x, mean, width=.6, color=color, alpha=.85, edgecolor="#222", linewidth=.9, zorder=2)
    ax.errorbar(x, mean, yerr=sd, fmt="none", ecolor="black", elinewidth=1.4, capsize=5, capthick=1.4, zorder=3)
    ax.set_xticks(x); ax.set_xticklabels([str(int(n)) for n in Ns])
    ax.set_xlabel(r"$N$"); ax.set_ylabel(ylabel); ax.set_title(title)
    if ylim: ax.set_ylim(*ylim)
    ax.grid(axis="x", visible=False)

def summarize(runs):
    Ns = sorted({int(r["N"]) for r in runs}); out = {}
    for n in Ns:
        rr = [r for r in runs if int(r["N"]) == n]
        g = lambda k: np.array([r[k] for r in rr if not np.isnan(r[k])])
        out[n] = {k: (g(k).mean() if len(g(k)) else np.nan, g(k).std(ddof=1) if len(g(k)) > 1 else 0.0) for k in ("T", "acc", "gap")}
    return Ns, out

def panels_abc(Ns, S):
    return {
        "a": dict(mean=[S[n]["T"][0] for n in Ns], sd=[S[n]["T"][1] for n in Ns], color="#7B62B0", title="Circuit size", ylabel=r"$T^{*}$ (circuit size)", ylim=(0, None)),
        "b": dict(mean=[S[n]["acc"][0] for n in Ns], sd=[S[n]["acc"][1] for n in Ns], color="#4A86C5", title="Test accuracy", ylabel="test accuracy", ylim=(0.78, 0.96)),
        "c": dict(mean=[S[n]["gap"][0] for n in Ns], sd=[S[n]["gap"][1] for n in Ns], color="#D4543F", title="Generalization gap", ylabel="generalization gap", ylim=(0, None)),
    }

def panel_d(ax, runs, legend=True):
    import matplotlib.cm as cm
    Ns = sorted({int(r["N"]) for r in runs}); cols = cm.viridis(np.linspace(0, .95, len(Ns)))
    marks = ["o", "s", "^", "D", "v"]
    pts = [(r["B"], r["gap"], int(r["N"])) for r in runs if not np.isnan(r["B"]) and not np.isnan(r["gap"]) and not (not np.isnan(r["ok"]) and r["ok"] == 0)]   # drops runs where Theorem 3 is not applicable (K* = 0)
    m = max(max(p[0] for p in pts), max(p[1] for p in pts)) * 1.15
    m = np.ceil(m * 100) / 100
    xs = np.array([0, m]); ax.fill_between(xs, 0, xs, color="#4CAF50", alpha=.10, zorder=0, linewidth=0)
    ax.plot(xs, xs, "--", color="#888", lw=1.4, zorder=1)
    for i, n in enumerate(Ns):
        P = [(b, g) for b, g, nn in pts if nn == n]
        if P: ax.scatter(*zip(*P), s=130, marker=marks[i % 5], color=cols[i], edgecolor="#111", linewidth=.9, zorder=3)
    ax.set_xlim(0, m); ax.set_ylim(0, m); ax.set_aspect("auto")
    ax.text(.62 * m, .15 * m, "bound holds", color="#3FA546", style="italic", fontsize=plt.rcParams["font.size"] * .9)
    ax.set_xlabel(r"$B_K$ (full Theorem 3 bound)"); ax.set_ylabel("empirical generalization gap")
    ax.set_title("Generalization gap vs. Caro et al.'s bound")
    if legend:
        h = [Line2D([], [], ls="--", color="#888", label="gap = bound")] + [
            Line2D([], [], ls="", marker=marks[i % 5], ms=11, mfc=cols[i], mec="#111", label=f"N={n}") for i, n in enumerate(Ns)]
        ax.legend(handles=h, loc="upper left", frameon=False, handletextpad=.4, labelspacing=.35)
    held = sum(g <= b for b, g, _ in pts); r = np.corrcoef([p[0] for p in pts], [p[1] for p in pts])[0, 1]
    print(f"panel d: {len(pts)} runs plotted, bound holds in {held}, Pearson r(gap, B_K) = {r:.2f}")

def save(fig, base, outdir, formats, dpi):
    for f in formats:
        p = os.path.join(outdir, f"{base}.{f}"); fig.savefig(p, dpi=dpi, bbox_inches="tight", facecolor="white"); print("wrote", p)
    plt.close(fig)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data"); ap.add_argument("--show-keys", action="store_true", help="print the fields found in the first metrics.json"); ap.add_argument("--out", default="figures_hires"); ap.add_argument("--dpi", type=int, default=600)
    ap.add_argument("--formats", nargs="+", default=["png", "pdf"]); ap.add_argument("--font", type=float, default=20, help="base font size (pt)")
    ap.add_argument("--panel-size", type=float, nargs=2, default=[6.0, 5.4], help="width height in inches per panel")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); style(a.font)
    W, H = a.panel_size
    runs = load_runs(a.data, a.show_keys) if a.data else None
    if runs: Ns, S = summarize(runs)
    else:
        Ns = sorted(TABLE1); S = {n: {"T": TABLE1[n][0:2], "acc": TABLE1[n][2:4], "gap": TABLE1[n][4:6]} for n in Ns}
        print("no --data: using paper Table 1 for panels a-c (panel d needs per-run data)")
    P = panels_abc(Ns, S)
    for k, p in P.items():                                   # single panels
        fig, ax = plt.subplots(figsize=(W, H)); bars(ax, Ns, p["mean"], p["sd"], p["color"], p["title"], p["ylabel"], p["ylim"])
        save(fig, f"fig1{k}_" + {"a": "circuit_size", "b": "test_accuracy", "c": "generalization_gap"}[k], a.out, a.formats, a.dpi)
    if runs:
        fig, ax = plt.subplots(figsize=(W * 1.1, H * 1.05)); panel_d(ax, runs); save(fig, "fig1d_gap_vs_bound", a.out, a.formats, a.dpi)
    # combined 2x2 (panel d only when data is available)
    fig, axs = plt.subplots(2, 2, figsize=(2 * W + .8, 2 * H + .8)); axs = axs.ravel()
    for ax, k in zip(axs, "abc"):
        p = P[k]; bars(ax, Ns, p["mean"], p["sd"], p["color"], p["title"], p["ylabel"], p["ylim"])
    if runs: panel_d(axs[3], runs)
    else: axs[3].axis("off")
    for ax, k in zip(axs, "abcd"): ax.text(-.02, 1.1, f"({k})", transform=ax.transAxes, fontsize=a.font * 1.2, fontweight="bold", va="bottom", ha="right")
    fig.tight_layout(); save(fig, "fig1_all", a.out, a.formats, a.dpi)

if __name__ == "__main__": main()
