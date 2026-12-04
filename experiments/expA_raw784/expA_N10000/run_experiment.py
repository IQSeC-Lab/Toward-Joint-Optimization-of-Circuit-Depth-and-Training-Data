"""
run_experiment.py  --  Experiment A, N=10000 (Q-FLAIR-faithful gate-by-gate growth)
==================================================================================
Fully standalone script (no imports from a shared src/ package).

This is a faithful reimplementation of Q-FLAIR's actual growth mechanism
(Jaeger, Elsaesser & Torabian, Phys. Rev. Research 2026, Sec. III), NOT a
layer-template approximation of it:

  PHASE 1 -- Q-FLAIR gate-by-gate growth:
    - Start from an EMPTY ansatz (just |0000>).
    - Each iteration, probe a pool of candidate gates (Rx, Ry, Rxx, Ryy in
      both weight-only and weight-data forms, plus fixed H, at every valid
      wire/wire-pair -- Eq. 25 of the paper) appended to the end of the
      current circuit.
    - For each variational candidate, use the analytic 2-point
      parameter-shift-style reconstruction (Eq. 14-17) to get the model
      output as a closed-form sinusoid of the candidate's rotation angle,
      for every training point, at a cost of only 2 quantum circuit
      evaluations per (generator, wire) group -- weight-only and
      weight-data variants of the SAME generator/wire share one
      reconstruction (Appendix A1's efficiency trick), and the alpha=0
      evaluation is reused from the previous iteration's baseline.
    - The resulting closed-form loss is minimized CLASSICALLY (grid search
      over theta in [-1,1], and over feature index k for weight-data
      gates) -- zero extra quantum cost for this step.
    - The single best candidate across the whole pool is compared to the
      current (pre-candidate) training loss. If the improvement is below
      DELTA_L = 1e-3, growth STOPS and this candidate is rejected (Q-FLAIR
      Sec. III / Appendix B1's exact stopping rule). Otherwise the
      candidate is appended permanently and growth continues.
    - Observable: the all-zero-state projector O = |0...0><0...0| (Eq. and
      Sec. III.A of the paper), NOT PauliZ(0) -- this also structurally
      avoids the "dead gate" issue a single-qubit-only observable can
      produce with certain entangling patterns, since a dead candidate
      (zero effect on the measurement) simply can never be selected by
      the greedy loss-improvement criterion in the first place.
    - NO cap on the number of gates: growth runs until the paper's own
      stopping rule fires, matching the paper as closely as possible.

  PHASE 2 -- joint fine-tune (this experiment's own addition, not in
  Q-FLAIR): Q-FLAIR itself freezes each gate's weight once found and never
  revisits it, so Caro et al.'s Theorem 3 notion of "K gates that change
  substantially during the optimization process" has no direct analogue
  in Phase 1 alone. To connect to Caro's bound, we take the finished
  Q-FLAIR ansatz (structure + Phase-1 weights as a warm start) and run a
  short joint Adam fine-tune over ALL trainable gate weights simultaneously
  (mini-batch, early stopping). K = gates whose |theta_final - theta_init|
  exceeds ACTIVE_GATE_DELTA during THIS phase; T = total trainable
  (weight or weight-data) gates in the final ansatz.

Run directly:
    python run_experiment.py

Outputs (per seed / run):
    run{k}/logs/growth_log.csv              (one row per gate candidacy)
    run{k}/logs/finetune_epoch_log.csv       (Phase-2 epoch-wise loss/acc)
    run{k}/results/metrics.json
    run{k}/results/ansatz.json               (full gate-by-gate circuit spec)
    run{k}/results/weights_final.npy
    run{k}/img/growth_curve.png              (train loss vs. #gates)
    run{k}/img/finetune_loss_curve.png
"""

import os
import sys

# ------------------------------------------------------------
# Redirect cache/config dirs into the work filesystem BEFORE importing
# sklearn/matplotlib/pennylane (home-directory quota workaround -- see
# earlier debugging session). Must happen before any of those imports.
# ------------------------------------------------------------
_THIS_DIR_EARLY = os.path.dirname(os.path.abspath(__file__))
_SATQML_ROOT_EARLY = os.path.abspath(os.path.join(_THIS_DIR_EARLY, "..", "..", ".."))
_CACHE_ROOT = os.path.join(_SATQML_ROOT_EARLY, "data", "_cache")
os.makedirs(_CACHE_ROOT, exist_ok=True)

_SKLEARN_CACHE = os.path.join(_CACHE_ROOT, "sklearn_data")
_MPL_CACHE = os.path.join(_CACHE_ROOT, "matplotlib")
_XDG_CACHE = os.path.join(_CACHE_ROOT, "xdg_cache")
for _d in (_SKLEARN_CACHE, _MPL_CACHE, _XDG_CACHE):
    os.makedirs(_d, exist_ok=True)

os.environ["SCIKIT_LEARN_DATA"] = _SKLEARN_CACHE
os.environ["MPLCONFIGDIR"] = _MPL_CACHE
os.environ["XDG_CACHE_HOME"] = _XDG_CACHE
os.environ.setdefault("TMPDIR", _CACHE_ROOT)

import csv
import json
import time
import numpy as np
import pennylane as qml
from pennylane import numpy as pnp
from pennylane.optimize import AdamOptimizer
from scipy.optimize import minimize_scalar

# ============================================================
# CONFIG
# ============================================================
N = 10000                    # training-pool size for this config folder
SEEDS = [0, 1, 2]           # run1, run2, run3

N_QUBITS = 5                 # matches Q-FLAIR's own QNN qubit ceiling (Appendix C1: "restricted to
                              # five qubits"); growth itself decides how many are actually used
N_FEATURES = 784             # Q-FLAIR's "MNIST 28x28" dataset (Table I), raw pixels, no PCA

GROWTH_DELTA_L = 1e-3        # Q-FLAIR's exact stopping threshold (Appendix B1: DeltaL_log < 1e-3)
THETA_GRID = np.linspace(-1.0, 1.0, 401)   # classical 1D weight search grid (weights constrained to [-1,1], Sec. III)
# Defensive-only runaway guard (NOT a design cap): training loss is
# provably non-increasing as gates are added (a new gate's worst-case
# optimum is theta=0, i.e. identity, reproducing the previous loss
# exactly), so improvement mathematically tapers toward DELTA_L on its
# own. This bound exists solely to stop an actual code bug from looping
# forever; it is far beyond anything the paper itself ever reaches
# (their reported circuits top out around ~100-150 gates).
_RUNAWAY_GUARD_ITERATIONS = 2000

# Phase 2 (joint fine-tune) settings
FT_MAX_EPOCHS = 50
FT_MIN_EPOCHS = 5
FT_PATIENCE = 5
FT_EARLY_STOP_MIN_DELTA = 1e-3
FT_BATCH_SIZE = 32
FT_LR = 0.01               # lowered from 0.05: joint Adam updates at 0.05 caused
                              # first-epoch catastrophic collapse in ~half of runs on
                              # raw-784-pixel circuits (up to 33 tightly-interacting
                              # gates sharing 5 qubits) -- a good Q-FLAIR circuit at
                              # >90% test accuracy was destroyed to ~50% (chance level)
                              # by epoch 1. Combined with the val-loss safety baseline
                              # below, this reduces how often the fallback is needed at
                              # all, rather than just safely catching it after the fact.
ACTIVE_GATE_DELTA = 0.05     # Caro et al. Theorem 3: "substantially changed" gate threshold

VALIDATION_FRACTION = 0.15
N_TEST = 1000
N_TRAIN_POOL_MAX = 12000    # must cover the largest N used across expA_N* folders (up to 10000)
DIGITS = (3, 5)

THIS_DIR = _THIS_DIR_EARLY
SATQML_ROOT = _SATQML_ROOT_EARLY
DATA_DIR = os.path.join(SATQML_ROOT, "data", "MNIST")
DATA_PATH = os.path.join(DATA_DIR, "mnist_3v5_raw784.npz")  # renamed from pca10 -> raw784 so any
                                                              # existing PCA-based cached file on
                                                              # disk is NOT silently reused


# ============================================================
# DATA: download-if-missing, then load
# ============================================================
def _try_openml():
    from sklearn.datasets import fetch_openml
    print(f"[data] Trying sklearn.datasets.fetch_openml('mnist_784') ... (cache dir: {_SKLEARN_CACHE})")
    mnist = fetch_openml("mnist_784", version=1, as_frame=False, parser="auto", data_home=_SKLEARN_CACHE)
    return mnist.data.astype(np.float32), mnist.target.astype(int)


def _try_torchvision():
    import torchvision
    print("[data] Trying torchvision.datasets.MNIST ...")
    tmp = os.path.join(DATA_DIR, "_torchvision_cache")
    train = torchvision.datasets.MNIST(tmp, train=True, download=True)
    test = torchvision.datasets.MNIST(tmp, train=False, download=True)
    X = np.concatenate([train.data.numpy(), test.data.numpy()], axis=0).reshape(-1, 784).astype(np.float32)
    y = np.concatenate([train.targets.numpy(), test.targets.numpy()], axis=0).astype(int)
    return X, y


def _try_keras():
    from tensorflow.keras.datasets import mnist as keras_mnist
    print("[data] Trying tensorflow.keras.datasets.mnist ...")
    (xtr, ytr), (xte, yte) = keras_mnist.load_data()
    X = np.concatenate([xtr, xte], axis=0).reshape(-1, 784).astype(np.float32)
    y = np.concatenate([ytr, yte], axis=0).astype(int)
    return X, y


def _download_and_preprocess_mnist():
    os.makedirs(DATA_DIR, exist_ok=True)
    rng = np.random.RandomState(0)

    X, y = None, None
    for backend in (_try_openml, _try_torchvision, _try_keras):
        try:
            X, y = backend()
            break
        except Exception as e:  # noqa: BLE001
            print(f"[data]   backend failed: {type(e).__name__}: {e}")

    synthetic = False
    if X is None:
        print("[data] WARNING: all download backends failed -- using SYNTHETIC placeholder data.")
        print("[data] Do NOT use this for real results. Check connectivity and rerun.")
        n = 4000
        X = rng.normal(size=(n, 784)).astype(np.float32)
        y = rng.choice([3, 5], size=n)
        X = X + (y == 5).astype(np.float32)[:, None] * 0.5
        synthetic = True

    mask = np.isin(y, DIGITS)
    X, y = X[mask], y[mask]
    y_pm1 = np.where(y == DIGITS[0], -1, 1).astype(np.int64)

    perm = rng.permutation(len(X))
    X, y_pm1 = X[perm], y_pm1[perm]

    n_test = min(N_TEST, len(X) // 3) if len(X) < N_TEST + N_TRAIN_POOL_MAX else N_TEST
    n_train_pool = min(N_TRAIN_POOL_MAX, len(X) - n_test)

    X_test, y_test = X[:n_test], y_pm1[:n_test]
    X_train_raw = X[n_test:n_test + n_train_pool]
    y_train_pool = y_pm1[n_test:n_test + n_train_pool]

    # NO PCA: raw pixel intensities (784 features, full resolution) rescaled
    # directly to [-pi, pi] per-feature for angle encoding -- matches
    # Q-FLAIR's "MNIST 28x28" dataset (Table I, d=784), not "MNIST PCA".
    train_min = X_train_raw.min(axis=0)
    train_max = X_train_raw.max(axis=0)
    span = np.where((train_max - train_min) == 0, 1.0, train_max - train_min)

    def rescale(Xp):
        return ((Xp - train_min) / span) * 2 * np.pi - np.pi

    X_train_final = rescale(X_train_raw).astype(np.float32)
    X_test_final = np.clip(rescale(X_test).astype(np.float32), -np.pi, np.pi)

    np.savez_compressed(DATA_PATH, X_train=X_train_final, y_train=y_train_pool,
                         X_test=X_test_final, y_test=y_test)
    with open(os.path.join(DATA_DIR, "meta.json"), "w") as f:
        json.dump({"synthetic": synthetic, "digits": list(DIGITS),
                   "n_train_pool": int(len(X_train_final)), "n_test": int(len(X_test_final))}, f, indent=2)
    print(f"[data] Saved dataset to {DATA_PATH} (synthetic={synthetic})")


def ensure_data():
    if os.path.exists(DATA_PATH):
        print(f"[data] Found existing dataset at {DATA_PATH}, using it.")
        return
    print(f"[data] No dataset found at {DATA_PATH}. Downloading + preprocessing now ...")
    _download_and_preprocess_mnist()


def get_run_data(n_samples, seed):
    d = np.load(DATA_PATH)
    X_pool, y_pool, X_test, y_test = d["X_train"], d["y_train"], d["X_test"], d["y_test"]
    rng = np.random.RandomState(seed)

    if n_samples > len(X_pool):
        raise ValueError(f"Requested N={n_samples} exceeds training pool size {len(X_pool)}.")

    idx = rng.choice(len(X_pool), size=n_samples, replace=False)
    X_sel, y_sel = X_pool[idx], y_pool[idx]

    n_val = max(1, int(round(VALIDATION_FRACTION * n_samples))) if n_samples >= 10 else 0
    if n_val > 0:
        perm = rng.permutation(n_samples)
        val_idx, tr_idx = perm[:n_val], perm[n_val:]
        X_tr, y_tr = X_sel[tr_idx], y_sel[tr_idx]
        X_val, y_val = X_sel[val_idx], y_sel[val_idx]
    else:
        X_tr, y_tr = X_sel, y_sel
        X_val, y_val = X_sel, y_sel

    return X_tr, y_tr, X_val, y_val, X_test, y_test


# ============================================================
# GATE POOL  (Q-FLAIR Eq. 25, QNN variant)
#   V = {Rx(t), Ry(t), Rx(t,xk), Ry(t,xk), Rxx(t), Ryy(t), Rxx(t,xk), Ryy(t,xk), H}
# ============================================================
RING_PAIRS = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)]      # 2-qubit gates on neighboring qubits only (5-qubit ring)
SINGLE_WIRES = [0, 1, 2, 3, 4]

# reconstruction "groups": (generator_name, wires) -- weight-only and weight-data
# variants of the SAME generator+wires share one reconstruction (Appendix A1)
RECON_GROUPS = (
    [("Rx", (w,)) for w in SINGLE_WIRES] +
    [("Ry", (w,)) for w in SINGLE_WIRES] +
    [("Rxx", p) for p in RING_PAIRS] +
    [("Ryy", p) for p in RING_PAIRS]
)
GATE_FUNC = {"Rx": qml.RX, "Ry": qml.RY, "Rxx": qml.IsingXX, "Ryy": qml.IsingYY}
FIXED_CANDIDATES = [("H", (w,)) for w in SINGLE_WIRES]


# ============================================================
# CIRCUIT CONSTRUCTION
# ============================================================
def _apply_committed_gate(op, x):
    """Apply one already-committed ansatz gate. x: batched array (Nb, 8) or None-safe."""
    t = op["type"]
    wires = list(op["wires"])
    if t == "H":
        qml.Hadamard(wires=wires[0])
        return
    if op["param_type"] == "weight":
        angle = op["theta"]
    else:  # weight_data
        angle = op["theta"] * x[:, op["feature_idx"]]
    GATE_FUNC[t](angle, wires=wires)


def _apply_ansatz(x, ansatz):
    for op in ansatz:
        _apply_committed_gate(op, x)


def make_probe_qnode(ansatz, probe_type=None, probe_wires=None, probe_alpha=None):
    """
    QNode measuring the all-zero-projector expectation for `ansatz`
    (already-committed gates), optionally followed by ONE probe gate at a
    FIXED scalar angle `probe_alpha` (used during reconstruction sweeps;
    None => H fixed gate; a fixed scalar => reconstruction shift).
    """
    dev = qml.device("default.qubit", wires=N_QUBITS)

    def circuit(x):
        _apply_ansatz(x, ansatz)
        if probe_type == "H":
            qml.Hadamard(wires=probe_wires[0])
        elif probe_type is not None:
            GATE_FUNC[probe_type](probe_alpha, wires=list(probe_wires))
        return qml.expval(qml.Projector(np.zeros(N_QUBITS, dtype=int), wires=range(N_QUBITS)))

    return qml.QNode(circuit, dev, interface="autograd")


def make_trainable_qnode(ansatz):
    """
    QNode for Phase 2: same fixed gate STRUCTURE as `ansatz`, but every
    weight/weight_data gate's angle is pulled from a flat trainable
    `theta_vec` argument (matching the order of trainable gates in ansatz)
    instead of the frozen value found during growth.
    """
    dev = qml.device("default.qubit", wires=N_QUBITS)

    def circuit(x, theta_vec):
        tv_idx = 0
        for op in ansatz:
            wires = list(op["wires"])
            if op["type"] == "H":
                qml.Hadamard(wires=wires[0])
                continue
            theta = theta_vec[tv_idx]
            tv_idx += 1
            if op["param_type"] == "weight":
                angle = theta
            else:
                angle = theta * x[:, op["feature_idx"]]
            GATE_FUNC[op["type"]](angle, wires=wires)
        return qml.expval(qml.Projector(np.zeros(N_QUBITS, dtype=int), wires=range(N_QUBITS)))

    qnode = qml.QNode(circuit, dev, interface="autograd")
    trainable_positions = [i for i, op in enumerate(ansatz) if op["type"] != "H"]
    return qnode, trainable_positions


def eval_batched(qnode, X):
    """Run qnode(X) and normalize the result to a length-len(X) numpy array,
    even if the circuit has no data-dependent gate yet (fully scalar output)."""
    out = qnode(X)
    out = np.array(out)
    if out.ndim == 0 or out.shape[0] != len(X):
        out = np.full(len(X), float(out))
    return out


# ============================================================
# LOSS
# ============================================================
def log_loss_np(y_true_pm1, y_pred):
    """Vectorized negative log-likelihood loss (Q-FLAIR/Caro convention).
    y_pred can be any broadcast-compatible shape; y_true_pm1 shape (N,)."""
    p = 0.5 + y_true_pm1 * y_pred / 2.0
    p = np.clip(p, 1e-9, 1.0)
    return -np.log(p)


def compute_metrics(y_true, y_pred_labels):
    y_true = np.asarray(y_true)
    y_pred_labels = np.asarray(y_pred_labels)
    tp = np.sum((y_true == 1) & (y_pred_labels == 1))
    tn = np.sum((y_true == -1) & (y_pred_labels == -1))
    fp = np.sum((y_true == -1) & (y_pred_labels == 1))
    fn = np.sum((y_true == 1) & (y_pred_labels == -1))
    accuracy = (tp + tn) / max(1, len(y_true))
    precision = tp / max(1, (tp + fp))
    recall = tp / max(1, (tp + fn))
    f1 = 2 * precision * recall / max(1e-12, (precision + recall)) if (precision + recall) > 0 else 0.0
    fnr = fn / max(1, (fn + tp))
    fpr = fp / max(1, (fp + tn))
    return {"accuracy": float(accuracy), "precision": float(precision), "recall": float(recall),
            "f1": float(f1), "fnr": float(fnr), "fpr": float(fpr),
            "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn)}


def best_threshold(y_true, y_pred_raw):
    """Simple ROC-style search over candidate thresholds b on raw predictions,
    maximizing balanced accuracy -- matches Q-FLAIR's own threshold
    selection procedure (Appendix B1), done entirely classically."""
    grid = np.linspace(np.min(y_pred_raw) - 1e-6, np.max(y_pred_raw) + 1e-6, 201)
    best_b, best_score = 0.0, -1.0
    y_true = np.asarray(y_true)
    for b in grid:
        pred_labels = np.where(y_pred_raw - b >= 0, 1, -1)
        tp = np.sum((y_true == 1) & (pred_labels == 1))
        tn = np.sum((y_true == -1) & (pred_labels == -1))
        p_pos = max(1, np.sum(y_true == 1))
        p_neg = max(1, np.sum(y_true == -1))
        balanced_acc = 0.5 * (tp / p_pos + tn / p_neg)
        if balanced_acc > best_score:
            best_score, best_b = balanced_acc, b
    return float(best_b)


# ============================================================
# PHASE 1: Q-FLAIR gate-by-gate growth
# ============================================================
def reconstruct_abc(z0, zp, zm):
    """Eq. 15-17 with alpha0=0 (centered shift)."""
    a = 0.5 * np.sqrt((2 * z0 - zp - zm) ** 2 + (zp - zm) ** 2)
    b = -np.arctan2(2 * z0 - zp - zm, zp - zm)
    c = 0.5 * (zp + zm)
    return a, b, c


def classical_min_weight_only(a, b, c, y_train):
    """Grid-search theta in [-1,1] minimizing mean log-loss for a weight-only
    candidate. Returns (best_loss, best_theta)."""
    theta = THETA_GRID[:, None]              # (G,1)
    pred = a[None, :] * np.sin(theta - b[None, :]) + c[None, :]   # (G,N)
    losses = log_loss_np(y_train[None, :], pred).mean(axis=1)     # (G,)
    i = int(np.argmin(losses))
    return float(losses[i]), float(THETA_GRID[i])


def classical_min_weight_data(a, b, c, y_train, X_train):
    """Bounded 1D scalar minimization of theta in [-1,1], searched
    independently for each candidate feature k, minimizing mean log-loss
    for a weight-data candidate. Returns (best_loss, best_theta, best_k).

    Uses scipy's bounded 1D minimizer (matches Q-FLAIR's own description:
    "solved numerically... via fine sampling with modest classical effort
    due to its one-dimensional bounded domain") rather than a brute-force
    grid, since a fixed 401-point grid searched over d=784 raw-pixel
    features (as opposed to d=10 PCA features) is computationally
    prohibitive: ~90 CPU-minutes per N=2000 run in early benchmarking.
    The bounded optimizer typically converges in ~15-30 function
    evaluations per feature instead of 401, a ~15-25x reduction, while
    still solving the same 1D bounded optimization problem to a
    comparable tolerance."""
    best_loss, best_theta, best_k = np.inf, 0.0, 0
    for k in range(N_FEATURES):
        xk = X_train[:, k]

        def neg_obj(theta, xk=xk):
            pred = a * np.sin(theta * xk - b) + c
            return float(log_loss_np(y_train, pred).mean())

        res = minimize_scalar(neg_obj, bounds=(-1.0, 1.0), method="bounded",
                               options={"xatol": 1e-3})
        if res.fun < best_loss:
            best_loss, best_theta, best_k = float(res.fun), float(res.x), k
    return best_loss, best_theta, best_k


def grow_ansatz(X_train, y_train, X_test, y_test, logs_dir):
    """Runs Q-FLAIR Phase 1 growth to convergence. Returns final ansatz
    (list of gate dicts) and the growth_rows log.

    After every ACCEPTED gate (not the final rejected candidate), also
    evaluates train/test accuracy of the ansatz-so-far using Q-FLAIR's own
    just-found weights (no Phase-2 fine-tuning yet). This builds an
    accuracy(T) trajectory "for free" from a single growth run, letting us
    check whether Q-FLAIR's own training-loss-based stopping point (T*)
    lands near the accuracy-optimal stopping point, or systematically
    over/undershoots it -- a question neither source paper asks, since
    Q-FLAIR never checks accuracy during growth (only training loss) and
    Caro never runs an actual growth algorithm to check against their bound.
    A per-iteration ROC-style threshold search is used (not a fixed 0
    threshold), since the projector observable outputs [0,1], not [-1,1]
    -- consistent with how the FINAL reported accuracy is computed."""
    ansatz = []
    growth_rows = []
    cumulative_evals = 0
    iteration = 0

    while True:
        iteration += 1
        if iteration > _RUNAWAY_GUARD_ITERATIONS:
            print(f"    [WARNING] runaway guard hit at {_RUNAWAY_GUARD_ITERATIONS} iterations -- "
                  f"stopping growth. This should not happen; check for a bug.")
            break

        # --- baseline: current ansatz alone (reused as z0 for every candidate) ---
        baseline_qnode = make_probe_qnode(ansatz)
        z0 = eval_batched(baseline_qnode, X_train)
        cumulative_evals += 1
        baseline_loss = float(log_loss_np(y_train, z0).mean())

        best = {"loss": np.inf}

        # --- variational candidates: 16 reconstruction groups, shared between
        #     weight-only and weight-data variants of the same generator/wires ---
        for gen_name, wires in RECON_GROUPS:
            qp = make_probe_qnode(ansatz, gen_name, wires, np.pi / 2)
            qm = make_probe_qnode(ansatz, gen_name, wires, -np.pi / 2)
            zp = eval_batched(qp, X_train)
            zm = eval_batched(qm, X_train)
            cumulative_evals += 2

            a, b, c = reconstruct_abc(z0, zp, zm)

            # weight-only variant
            loss_w, theta_w = classical_min_weight_only(a, b, c, y_train)
            if loss_w < best["loss"]:
                best = {"loss": loss_w, "type": gen_name, "wires": wires,
                        "param_type": "weight", "theta": theta_w, "feature_idx": None}

            # weight-data variant (feature selection is entirely classical)
            loss_wd, theta_wd, k_wd = classical_min_weight_data(a, b, c, y_train, X_train)
            if loss_wd < best["loss"]:
                best = {"loss": loss_wd, "type": gen_name, "wires": wires,
                        "param_type": "weight_data", "theta": theta_wd, "feature_idx": k_wd}

        # --- fixed candidates (H): direct evaluation, no reconstruction/optimization ---
        for gen_name, wires in FIXED_CANDIDATES:
            qh = make_probe_qnode(ansatz, "H", wires)
            zh = eval_batched(qh, X_train)
            cumulative_evals += 1
            loss_h = float(log_loss_np(y_train, zh).mean())
            if loss_h < best["loss"]:
                best = {"loss": loss_h, "type": "H", "wires": wires,
                        "param_type": "fixed", "theta": None, "feature_idx": None}

        loss_improvement = baseline_loss - best["loss"]
        stopped = loss_improvement < GROWTH_DELTA_L

        row = {
            "iteration": iteration, "n_gates_before": len(ansatz),
            "candidate_type": best["type"], "candidate_wires": str(best["wires"]),
            "param_type": best["param_type"],
            "feature_idx": best["feature_idx"] if best["feature_idx"] is not None else "",
            "theta": best["theta"] if best["theta"] is not None else "",
            "train_loss_before": baseline_loss, "train_loss_after_candidate": best["loss"],
            "loss_improvement": loss_improvement, "stopped": stopped,
            "cumulative_circuit_evals": cumulative_evals,
            "train_acc_after_gate": "", "test_acc_after_gate": "", "threshold_used": "",
        }

        if stopped:
            growth_rows.append(row)
            break

        ansatz.append({k: v for k, v in best.items() if k != "loss"})

        # --- accuracy(T) trajectory point for the newly-grown ansatz ---
        grown_qnode = make_probe_qnode(ansatz)
        train_pred_iter = eval_batched(grown_qnode, X_train)
        test_pred_iter = eval_batched(grown_qnode, X_test)
        cumulative_evals += 2
        b_iter = best_threshold(y_train, train_pred_iter)
        train_acc_iter = float(np.mean(np.where(train_pred_iter - b_iter >= 0, 1, -1) == np.array(y_train)))
        test_acc_iter = float(np.mean(np.where(test_pred_iter - b_iter >= 0, 1, -1) == np.array(y_test)))
        row["train_acc_after_gate"] = train_acc_iter
        row["test_acc_after_gate"] = test_acc_iter
        row["threshold_used"] = b_iter
        row["cumulative_circuit_evals"] = cumulative_evals

        growth_rows.append(row)

    save_growth_log(growth_rows, logs_dir)
    return ansatz, growth_rows


# ============================================================
# PHASE 2: joint fine-tune (for Caro's K)
# ============================================================
def batch_iter(n, batch_size, rng):
    idx = rng.permutation(n)
    for start in range(0, n, batch_size):
        yield idx[start:start + batch_size]


def finetune_ansatz(ansatz, X_train, y_train, X_val, y_val, seed):
    qnode, trainable_positions = make_trainable_qnode(ansatz)
    T = len(trainable_positions)

    theta_init = np.array([ansatz[i]["theta"] for i in trainable_positions], dtype=float)
    if T == 0:
        # degenerate case: ansatz is empty or all-fixed (extremely unlikely, but handle gracefully)
        return {"qnode": qnode, "theta_init": theta_init, "theta_final": theta_init,
                "history": [], "n_epochs_trained": 0, "T": 0, "K": 0,
                "delta_theta": np.array([]), "used_fallback": True,
                "baseline_val_loss": 0.0, "best_val_loss": 0.0}

    theta = pnp.array(theta_init, requires_grad=True)
    opt = AdamOptimizer(stepsize=FT_LR)
    rng = np.random.RandomState(seed)
    n_train = len(X_train)
    eff_batch = min(FT_BATCH_SIZE, max(1, n_train))

    # --- SAFETY BASELINE: evaluate val_loss at theta_init (Q-FLAIR's own
    # Phase-1 weights) BEFORE any fine-tune training happens. Without this,
    # best_val_loss starts at +inf, so epoch 1's result automatically "wins"
    # and gets kept even if fine-tuning catastrophically destroyed an
    # already-excellent Phase-1 circuit -- observed in practice on the
    # raw-784-pixel MNIST sweep, where Phase 1 alone reached >90% test
    # accuracy but an unguarded Phase 2 collapsed some runs to ~50% (chance
    # level) from epoch 1 onward, and the old code silently reported that
    # collapsed result as "best" since nothing beat it after. This baseline
    # guarantees Phase 2 can only match or improve on Phase 1, never harm it.
    baseline_val_preds = eval_batched(lambda X: qnode(X, theta), X_val)
    baseline_val_loss = float(log_loss_np(y_val, baseline_val_preds).mean())

    history = []
    best_val_loss = baseline_val_loss
    best_theta = pnp.array(theta, requires_grad=False)
    epochs_no_improve = 0

    epoch = 0
    for epoch in range(1, FT_MAX_EPOCHS + 1):
        for batch_idx in batch_iter(n_train, eff_batch, rng):
            Xb, yb = X_train[batch_idx], y_train[batch_idx]

            def cost_fn(th, Xb=Xb, yb=yb):
                preds = qnode(Xb, th)
                p = 0.5 + pnp.array(yb) * preds / 2.0
                p = pnp.clip(p, 1e-9, 1.0)
                return pnp.mean(-pnp.log(p))

            theta = opt.step(cost_fn, theta)

        train_preds = eval_batched(lambda X: qnode(X, theta), X_train)
        val_preds = eval_batched(lambda X: qnode(X, theta), X_val)
        train_loss = float(log_loss_np(y_train, train_preds).mean())
        val_loss = float(log_loss_np(y_val, val_preds).mean())
        train_acc = float(np.mean(np.where(train_preds >= 0, 1, -1) == np.array(y_train)))
        val_acc = float(np.mean(np.where(val_preds >= 0, 1, -1) == np.array(y_val)))

        history.append({"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
                         "val_loss": val_loss, "val_acc": val_acc})

        if val_loss < best_val_loss - FT_EARLY_STOP_MIN_DELTA:
            best_val_loss = val_loss
            best_theta = pnp.array(theta, requires_grad=False)
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if epoch >= FT_MIN_EPOCHS and epochs_no_improve >= FT_PATIENCE:
            break

    theta_final = np.array(best_theta)
    delta_theta = np.abs(theta_final - theta_init)
    K = int(np.sum(delta_theta > ACTIVE_GATE_DELTA))
    # True if fine-tuning never beat the pre-training baseline, i.e. the
    # safety fallback kept Phase 1's original weights unchanged. Useful to
    # report directly (e.g. "fine-tuning improved on Q-FLAIR's own circuit
    # in X of 15 runs") rather than inferring it indirectly from K==0.
    used_fallback = bool(best_val_loss >= baseline_val_loss)

    return {"qnode": qnode, "theta_init": theta_init, "theta_final": theta_final,
            "history": history, "n_epochs_trained": epoch, "T": T, "K": K,
            "delta_theta": delta_theta, "used_fallback": used_fallback,
            "baseline_val_loss": baseline_val_loss, "best_val_loss": best_val_loss}


# ============================================================
# I/O HELPERS
# ============================================================
def ensure_run_dirs(run_dir):
    logs_dir = os.path.join(run_dir, "logs")
    results_dir = os.path.join(run_dir, "results")
    img_dir = os.path.join(run_dir, "img")
    for d in (logs_dir, results_dir, img_dir):
        os.makedirs(d, exist_ok=True)
    return logs_dir, results_dir, img_dir


def save_growth_log(rows, logs_dir):
    path = os.path.join(logs_dir, "growth_log.csv")
    fieldnames = ["iteration", "n_gates_before", "candidate_type", "candidate_wires",
                  "param_type", "feature_idx", "theta", "train_loss_before",
                  "train_loss_after_candidate", "loss_improvement", "stopped",
                  "cumulative_circuit_evals", "train_acc_after_gate", "test_acc_after_gate",
                  "threshold_used"]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def save_finetune_log(history, logs_dir):
    path = os.path.join(logs_dir, "finetune_epoch_log.csv")
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "train_acc", "val_loss", "val_acc"])
        writer.writeheader()
        for row in history:
            writer.writerow(row)


def save_growth_curve(rows, img_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    n_gates = [r["n_gates_before"] for r in rows]
    loss_before = [r["train_loss_before"] for r in rows]

    # accuracy trajectory only exists for accepted (non-stopped) rows
    acc_gates = [r["n_gates_before"] + 1 for r in rows if r["train_acc_after_gate"] != ""]
    train_acc = [r["train_acc_after_gate"] for r in rows if r["train_acc_after_gate"] != ""]
    test_acc = [r["test_acc_after_gate"] for r in rows if r["test_acc_after_gate"] != ""]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(n_gates, loss_before, "o-", color="tab:red")
    axes[0].set_xlabel("Number of gates in ansatz")
    axes[0].set_ylabel("Training log loss (before this iteration's candidate)")
    axes[0].set_title("Growth: training loss")

    if acc_gates:
        axes[1].plot(acc_gates, train_acc, "o-", color="gray", label="train acc")
        axes[1].plot(acc_gates, test_acc, "s-", color="tab:blue", label="test acc")
        axes[1].set_xlabel("Number of gates in ansatz")
        axes[1].set_ylabel("accuracy")
        axes[1].legend()
        axes[1].set_title("Growth: accuracy(T) trajectory")

    fig.suptitle(f"Q-FLAIR growth curve (N={N})")
    fig.tight_layout()
    fig.savefig(os.path.join(img_dir, "growth_curve.png"), dpi=120)
    plt.close(fig)


def save_finetune_curve(history, img_dir):
    if not history:
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, [h["train_loss"] for h in history], label="train loss")
    axes[0].plot(epochs, [h["val_loss"] for h in history], label="val loss")
    axes[0].set_xlabel("epoch"); axes[0].set_ylabel("log loss"); axes[0].legend()
    axes[0].set_title("Phase-2 fine-tune loss")
    axes[1].plot(epochs, [h["train_acc"] for h in history], label="train acc")
    axes[1].plot(epochs, [h["val_acc"] for h in history], label="val acc")
    axes[1].set_xlabel("epoch"); axes[1].set_ylabel("accuracy"); axes[1].legend()
    axes[1].set_title("Phase-2 fine-tune accuracy")
    fig.tight_layout()
    fig.savefig(os.path.join(img_dir, "finetune_loss_curve.png"), dpi=120)
    plt.close(fig)


# ============================================================
# MAIN PER-SEED RUN
# ============================================================
def caro_theorem3_full_bound(delta_theta, T, N, M=1):
    """Full two-term Caro et al. Theorem 3 bound, minimized over K:
        min_{K=0..T} [ sqrt(K log(MT) / N) + sum_{k=K+1}^{T} M * Delta_k ]
    where Delta_1 >= Delta_2 >= ... >= Delta_T (sorted descending).

    This is the COMPLETE bound, not the single-term sqrt(K log T / N)
    approximation used elsewhere -- that simplification silently drops the
    residual-drift sum term, which matters whenever gates move by amounts
    close to (but under) the K-defining threshold. Returns (best_bound,
    best_K) where best_K is the Theorem-3-optimal K, which will generally
    differ from the fixed-threshold K used elsewhere in this script.

    NOTE: when delta_theta is all exactly zero (i.e. Phase 2's safety
    fallback triggered and no training occurred at all), this bound is
    mathematically forced to 0 regardless of formula correctness -- that
    is NOT a meaningful generalization guarantee in that case, since
    Theorem 3 is measuring a training process that did nothing. Callers
    should check `used_fallback` and treat this bound as not applicable
    (not just "very tight") whenever it is True.
    """
    if T == 0:
        return 0.0, 0
    delta_sorted = np.sort(np.abs(delta_theta))[::-1]  # descending
    logMT = np.log(max(M * T, 2))
    best_bound, best_K = np.inf, 0
    for K in range(0, T + 1):
        sqrt_term = np.sqrt(K * logMT / N)
        sum_term = float(np.sum(delta_sorted[K:])) * M
        bound = sqrt_term + sum_term
        if bound < best_bound:
            best_bound, best_K = bound, K
    return float(best_bound), best_K


def run_for_seed(seed, run_dir):
    logs_dir, results_dir, img_dir = ensure_run_dirs(run_dir)

    X_tr, y_tr, X_val, y_val, X_test, y_test = get_run_data(N, seed)

    t0 = time.time()
    print(f"    [phase1] growing ansatz (Q-FLAIR gate-by-gate) ...")
    ansatz, growth_rows = grow_ansatz(X_tr, y_tr, X_test, y_test, logs_dir)
    phase1_time = time.time() - t0
    save_growth_curve(growth_rows, img_dir)

    n_gates_total = len(ansatz)
    n_trainable_gates = sum(1 for op in ansatz if op["type"] != "H")
    n_h_gates = n_gates_total - n_trainable_gates
    total_circuit_evals = growth_rows[-1]["cumulative_circuit_evals"] if growth_rows else 0

    print(f"    [phase1] done: {n_gates_total} gates ({n_trainable_gates} trainable, {n_h_gates} fixed H), "
          f"{len(growth_rows)} iterations, {total_circuit_evals} circuit evals, {phase1_time:.1f}s")

    t1 = time.time()
    print(f"    [phase2] joint fine-tune (Caro's K) ...")
    ft = finetune_ansatz(ansatz, X_tr, y_tr, X_val, y_val, seed=seed)
    phase2_time = time.time() - t1
    save_finetune_log(ft["history"], logs_dir)
    save_finetune_curve(ft["history"], img_dir)

    T = ft["T"]
    K = ft["K"]
    print(f"    [phase2] done: T={T}  K={K}  epochs={ft['n_epochs_trained']}  {phase2_time:.1f}s")

    # --- final evaluation using fine-tuned weights ---
    qnode = ft["qnode"]
    theta_final = ft["theta_final"]
    train_preds_raw = eval_batched(lambda X: qnode(X, theta_final), X_tr)
    test_preds_raw = eval_batched(lambda X: qnode(X, theta_final), X_test)

    b_star = best_threshold(y_tr, train_preds_raw)
    train_labels = np.where(train_preds_raw - b_star >= 0, 1, -1)
    test_labels = np.where(test_preds_raw - b_star >= 0, 1, -1)

    train_metrics = compute_metrics(y_tr, train_labels)
    train_metrics["log_loss"] = float(log_loss_np(y_tr, train_preds_raw).mean())
    test_metrics = compute_metrics(y_test, test_labels)
    test_metrics["log_loss"] = float(log_loss_np(y_test, test_preds_raw).mean())

    gen_gap = abs(train_metrics["accuracy"] - test_metrics["accuracy"])

    B_T = float(np.sqrt(T * np.log(max(T, 2)) / N)) if T > 0 else 0.0
    B_K = float(np.sqrt(max(K, 1e-9) * np.log(max(T, 2)) / N)) if K > 0 else 0.0

    # Full two-term Caro et al. Theorem 3 bound (not the single-term
    # approximation above). Meaningless when Phase 2's safety fallback
    # triggered (no training occurred, so any drift-based bound is
    # trivially/vacuously 0) -- callers must check
    # caro_theorem3_applicable before trusting B_K_full.
    B_K_full, K_caro_optimal = caro_theorem3_full_bound(ft["delta_theta"], T, N)
    caro_theorem3_applicable = not ft["used_fallback"]

    result = {
        "config": {"N": N, "seed": seed, "growth_delta_L": GROWTH_DELTA_L, "observable": "all_zero_projector"},
        "n_gates_total": n_gates_total, "n_trainable_gates": n_trainable_gates, "n_H_gates": n_h_gates,
        "n_growth_iterations": len(growth_rows), "total_circuit_evals_phase1": total_circuit_evals,
        "T": T, "K": K, "B_T": B_T, "B_K": B_K,
        "B_K_full_theorem3": B_K_full, "K_caro_optimal": K_caro_optimal,
        "caro_theorem3_applicable": caro_theorem3_applicable,
        "phase2_used_fallback": ft["used_fallback"],
        "phase2_baseline_val_loss": ft["baseline_val_loss"],
        "phase2_best_val_loss": ft["best_val_loss"],
        "decision_threshold_b": b_star,
        "generalization_gap_accuracy": gen_gap,
        "phase1_time_sec": phase1_time, "phase2_time_sec": phase2_time,
        "total_time_sec": phase1_time + phase2_time,
        "train_metrics": train_metrics, "test_metrics": test_metrics,
    }
    with open(os.path.join(results_dir, "metrics.json"), "w") as f:
        json.dump(result, f, indent=2)

    ansatz_serializable = [
        {**op, "wires": list(op["wires"])} for op in ansatz
    ]
    with open(os.path.join(results_dir, "ansatz.json"), "w") as f:
        json.dump({"ansatz": ansatz_serializable, "theta_final": theta_final.tolist()}, f, indent=2)

    np.save(os.path.join(results_dir, "weights_final.npy"), theta_final)

    print(f"  run seed={seed}: gates={n_gates_total} T={T} K={K}  "
          f"test_acc={test_metrics['accuracy']:.4f}  gen_gap={gen_gap:.4f}  "
          f"total_time={phase1_time + phase2_time:.1f}s\n")

    return result


def main():
    ensure_data()
    print(f"[run_experiment] Experiment A (Q-FLAIR-faithful growth), N={N}, "
          f"growth_delta_L={GROWTH_DELTA_L}, no gate cap")
    for i, seed in enumerate(SEEDS, start=1):
        run_dir = os.path.join(THIS_DIR, f"run{i}")
        print(f"[run_experiment] --- run{i} (seed={seed}) ---")
        run_for_seed(seed, run_dir)
    print("[run_experiment] Done.")


if __name__ == "__main__":
    main()
