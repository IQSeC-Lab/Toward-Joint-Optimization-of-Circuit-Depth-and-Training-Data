# Toward Joint Optimization of Circuit Depth and Training Data Size in Adaptively Grown Quantum Classifiers

Code, results and figures for our NeurIPS 2026 workshop paper (SaTQuML).

**Authors:** Saeefa Rubaiyet Nowmi, Md Mahmuduzzaman Kamol, Mohammad Saidur Rahman
**Project page:** https://iqsec-lab.github.io/Toward-Joint-Optimization-of-Circuit-Depth-and-Training-Data/

## What this repository does

[Q-FLAIR](https://doi.org/10.1103/PhysRevResearch.8.023247) grows a quantum feature-map circuit one gate at a time and stops when the training loss stops improving. [Caro et al.](https://www.nature.com/articles/s41467-022-32550-3) bound the generalization error of a model with `T` trainable gates by `O(sqrt(T log T / N))`, which tightens to `O(sqrt(K log(MT) / N))` when only `K` gates change substantially during training.

We ask two questions:

1. Does Q-FLAIR's stopping rule pick larger or smaller circuits as the training-set size `N` grows?
2. Does the generalization gap track Caro et al.'s bound?

To answer them we run Q-FLAIR's growth mechanism (Phase 1) at five training-set sizes on raw 784-pixel MNIST 3 vs 5. We then add a short joint Adam fine-tune (Phase 2) so that Caro et al.'s `K` can be measured.

## Results at a glance

Mean ± SD over 3 seeds.

| N | T* (circuit size) | test accuracy | generalization gap |
|------:|---------------:|--------------:|-------------------:|
| 2000  | 22.67 ± 9.07 | 0.892 ± 0.028 | 0.0089 ± 0.0047 |
| 4000  | 16.33 ± 2.52 | 0.841 ± 0.008 | 0.0141 ± 0.0123 |
| 6000  | 20.67 ± 4.73 | 0.892 ± 0.027 | 0.0045 ± 0.0028 |
| 8000  | 18.00 ± 1.00 | 0.882 ± 0.001 | 0.0048 ± 0.0024 |
| 10000 | 22.67 ± 8.96 | 0.874 ± 0.022 | 0.0128 ± 0.0101 |

- No joint depth–data scaling pattern: circuit size (16–23 gates) and accuracy (84–89%) are non-monotone in `N`.
- The gap is below the full Theorem 3 bound in all 14 applicable runs. One run (N = 10000) made no progress in Phase 2, so the bound is trivially zero there and the run is excluded.
- The gap correlates only weakly with the bound (r = 0.12, against r = 0.05 for `T` alone).

The figures are in [`experiments/expA_raw784/figures_hires/`](experiments/expA_raw784/figures_hires) (PNG, PDF and SVG).

## Repository layout

```
.
├── README.md
├── requirements.txt
├── docs/                              # project page (GitHub Pages)
├── data/                              # MNIST download cache (created on first run)
└── experiments/
    └── expA_raw784/                   # the experiment reported in the paper
        ├── expA_N2000/ … expA_N10000/ # one folder per training-set size N
        │   ├── run_experiment.py      # the full pipeline (Phase 1 + Phase 2), N is set at the top
        │   ├── submit_expA_N*.slurm   # Slurm job script
        │   └── run1/ run2/ run3/      # one folder per seed (seeds 0, 1, 2)
        │       ├── results/           # metrics.json, ansatz.json, weights_final.npy
        │       ├── logs/              # growth_log.csv, finetune_epoch_log.csv
        │       └── img/               # growth_curve.png, finetune_loss_curve.png
        ├── make_figures.py            # high-resolution Figure 1 (a–d) from the run results
        ├── make_figure1_headline.py   # earlier bar-chart version of Figure 1
        └── figures_hires/             # generated figures
```

The five `run_experiment.py` files are identical except for the value of `N`.

## Installation

Python 3.10 is what we used.

```bash
conda create -n satqml python=3.10 -y
conda activate satqml
pip install -r requirements.txt
```

`requirements.txt` pins PennyLane 0.42.3. The circuits and the Adam optimizer interface follow that version.

## Data

You do not need to download anything by hand. On the first run, `run_experiment.py` downloads MNIST, keeps digits 3 and 5, rescales the 784 raw pixels to [−π, π] using training-set statistics, and saves

```
data/MNIST/mnist_3v5_raw784.npz
```

The download is tried through scikit-learn (OpenML `mnist_784`) first, then `torchvision`, then `keras`. Downloaded files are cached under `data/_cache/`. Every run draws its training set from this file with its own seed and tests on the same fixed set of 1000 held-out examples.

## Running an experiment

Each `expA_N<N>` folder trains 3 seeds at one training-set size. From the repository root:

```bash
python experiments/expA_raw784/expA_N2000/run_experiment.py
```

For each seed this writes a `run1/`, `run2/`, `run3/` folder next to the script. A run takes minutes to tens of minutes, depending on `N` and the number of gates.

To reproduce the whole sweep, run the same command for `expA_N2000`, `expA_N4000`, `expA_N6000`, `expA_N8000` and `expA_N10000`.

### On a Slurm cluster

```bash
cd experiments/expA_raw784/expA_N2000
sbatch submit_expA_N2000.slurm
```

Before you submit, edit the script for your cluster: `--account`, `--partition`, `--qos`, the `conda activate` path and the `cd` path. The 8-hour time limit is a safety ceiling, not an expected runtime.

### What a run does

**Phase 1 (Q-FLAIR growth).** The circuit starts empty on a 5-qubit ring. Each iteration tries every candidate gate from the pool (Rx, Ry, Rxx, Ryy in weight and weight-data forms, plus H), rebuilds each candidate's output analytically, and picks the best weight and pixel with a bounded scalar minimizer. Growth stops the first time the training-loss gain falls below `GROWTH_DELTA_L = 1e-3`. There is no cap on circuit size.

**Phase 2 (joint fine-tune).** The finished circuit is fine-tuned with Adam over all weights at once. `K` is the number of gates whose weight moves by more than `ACTIVE_GATE_DELTA = 0.05`. The validation loss before fine-tuning is kept as a baseline, and the better of the two weight sets is used.

### Settings you can change

All settings are constants at the top of `run_experiment.py`.

| Constant | Default | Meaning |
|---|---|---|
| `N` | per folder | Training-set size |
| `SEEDS` | `[0, 1, 2]` | One seed per `run<k>` folder |
| `N_QUBITS` | 5 | Qubits in the ring |
| `GROWTH_DELTA_L` | `1e-3` | Q-FLAIR stopping threshold on the loss gain |
| `FT_LR` | `0.01` | Phase 2 Adam learning rate |
| `FT_MAX_EPOCHS`, `FT_PATIENCE` | 50, 5 | Phase 2 length and early stopping |
| `ACTIVE_GATE_DELTA` | `0.05` | Weight movement that makes a gate "active" (defines `K`) |
| `VALIDATION_FRACTION` | 0.15 | Share of the training set used for validation |
| `N_TEST` | 1000 | Size of the fixed test set |

## Output files

Each `run<k>/results/metrics.json` holds the numbers used in the paper:

| Field | Meaning |
|---|---|
| `T` | Number of trainable gates in the final circuit (T*) |
| `K` | Gates whose weight moved by more than 0.05 in Phase 2 |
| `B_T` | Caro et al. bound using all `T` gates |
| `B_K` | Single-term bound using the `K` active gates |
| `B_K_full_theorem3` | Full two-term Theorem 3 bound, minimized over K (plotted in Fig. 1d) |
| `K_caro_optimal` | The `K` that minimizes the full bound |
| `caro_theorem3_applicable` | `false` when Phase 2 made no change, so the bound is trivially zero |
| `generalization_gap_accuracy` | Absolute difference between train and test accuracy |
| `test_metrics`, `train_metrics` | Accuracy, precision, recall, F1, log loss and confusion counts |
| `phase2_used_fallback` | `true` if Phase 2 was rejected in favour of the Phase 1 weights |

`results/ansatz.json` lists the circuit gate by gate (type, wires, weight, and the pixel index for weight-data gates). `logs/growth_log.csv` has one row per Phase 1 iteration.

## Reproducing the figures

```bash
cd experiments/expA_raw784
python make_figures.py --data . --dpi 600 --formats png pdf svg
```

This reads every `expA_N*/run*/results/metrics.json` and writes Figure 1 (a–d), each panel on its own plus a combined 2×2, to `figures_hires/`.

Useful options:

| Option | Default | Meaning |
|---|---|---|
| `--data` | none | Folder with the `expA_N*` runs. Without it, panels (a)–(c) are drawn from the paper's Table 1 and panel (d) is skipped. |
| `--out` | `figures_hires` | Output folder |
| `--dpi` | 600 | Resolution of the PNG files |
| `--formats` | `png pdf` | Any of `png`, `pdf`, `svg` |
| `--font` | 20 | Base font size in points (Calibri is used if installed) |
| `--panel-size` | `6.0 5.4` | Width and height of each panel in inches |
| `--show-keys` | off | Print the fields found in the first `metrics.json` |

The script prints how many runs are plotted in panel (d), how many are under the bound, and the correlation. With the included results this should read 14 runs, 14 under the bound, r = 0.12.

## Project page

The page in `docs/` is served by GitHub Pages. To publish it, open the repository's **Settings → Pages**, choose **Deploy from a branch**, select branch `main` and folder `/docs`, and save.

## Citation

```bibtex
@inproceedings{nowmi2026jointoptimization,
  title     = {Toward Joint Optimization of Circuit Depth and Training Data Size
               in Adaptively Grown Quantum Classifiers},
  author    = {Nowmi, Saeefa Rubaiyet and Kamol, Md Mahmuduzzaman and Rahman, Mohammad Saidur},
  booktitle = {NeurIPS 2026 Workshop on Secure and Trustworthy Quantum Machine Learning (SaTQuML)},
  year      = {2026}
}
```

## References

1. M. C. Caro, H.-Y. Huang, M. Cerezo, K. Sharma, A. Sornborger, L. Cincio, P. J. Coles. Generalization in quantum machine learning from few training data. *Nature Communications* 13:4919, 2022.
2. J. Jäger, P. Elsässer, E. Torabian. Quantum feature-map learning with reduced resource overhead. *Physical Review Research* 8:023247, 2026.
