#!/usr/bin/env python3
"""
HOSVD + SVM for gas sensor drift classification
UCI Gas Sensor Array Drift Dataset (ID 224)

Train: batches 1-2
Test:  batches 3-10 (each reported separately)
Rank selection: batch 3 only (validation), reported test averages include batch 3.
"""

import io
import time
import warnings
import zipfile
from collections import Counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import requests
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings('ignore')

GAS_NAMES = {
    1: 'Ethanol', 2: 'Ethylene', 3: 'Ammonia',
    4: 'Acetaldehyde', 5: 'Acetone', 6: 'Toluene'
}
TEST_BATCHES = list(range(3, 11))
VAL_BATCH = 3
KERNELS = ['linear', 'poly', 'rbf']
N_SENSORS, N_FEATURES = 16, 8


# ──────────────────────────────────────────────────────────────────────────────
# DATA LOADING
# ──────────────────────────────────────────────────────────────────────────────

def load_dataset():
    url = 'https://archive.ics.uci.edu/static/public/224/gas+sensor+array+drift+dataset.zip'
    r = requests.get(url, timeout=120)
    r.raise_for_status()
    z = zipfile.ZipFile(io.BytesIO(r.content))

    batches = {}
    for name in sorted(z.namelist()):
        if not name.endswith('.dat'):
            continue
        lines = z.read(name).decode('utf-8').strip().split('\n')
        n = len(lines)
        X = np.zeros((n, N_SENSORS, N_FEATURES), dtype=np.float32)
        y = np.zeros(n, dtype=int)
        for i, line in enumerate(lines):
            parts = line.split()
            y[i] = int(parts[0])
            for feat in parts[1:]:
                idx, val = feat.split(':')
                idx = int(idx) - 1
                X[i, idx // N_FEATURES, idx % N_FEATURES] = float(val)
        batch_num = int(name.split('batch')[1].split('.')[0])
        batches[batch_num] = (X, y)
    return batches


# ──────────────────────────────────────────────────────────────────────────────
# HOSVD
# ──────────────────────────────────────────────────────────────────────────────

def hosvd_fit(X_train, r1, r2):
    """Factor matrices from the training tensor only (sensor mode and feature mode)."""
    N, I1, I2 = X_train.shape
    X1 = X_train.transpose(1, 0, 2).reshape(I1, -1)
    U1_full, s1, _ = np.linalg.svd(X1, full_matrices=False)
    X2 = X_train.transpose(2, 0, 1).reshape(I2, -1)
    U2_full, s2, _ = np.linalg.svd(X2, full_matrices=False)

    U1 = U1_full[:, :r1]
    U2 = U2_full[:, :r2]
    core_train = hosvd_transform(X_train, U1, U2)
    return U1, U2, core_train, s1, s2


def hosvd_transform(X, U1, U2):
    """Project each sample: core = U1^T X U2."""
    N = X.shape[0]
    core = np.zeros((N, U1.shape[1], U2.shape[1]), dtype=np.float32)
    for i in range(N):
        core[i] = U1.T @ X[i] @ U2
    return core


def hosvd_reconstruct(core, U1, U2):
    """Reconstruct: X_hat = U1 core U2^T."""
    N = core.shape[0]
    X_recon = np.zeros((N, N_SENSORS, N_FEATURES), dtype=np.float32)
    for i in range(N):
        X_recon[i] = U1 @ core[i] @ U2.T
    return X_recon


def relative_reconstruction_error(X_orig, X_recon):
    flat_o = X_orig.reshape(X_orig.shape[0], -1)
    flat_r = X_recon.reshape(X_recon.shape[0], -1)
    return np.linalg.norm(flat_o - flat_r, 'fro') / np.linalg.norm(flat_o, 'fro')


def absolute_reconstruction_error(X_orig, X_recon):
    flat_o = X_orig.reshape(X_orig.shape[0], -1)
    flat_r = X_recon.reshape(X_recon.shape[0], -1)
    return np.linalg.norm(flat_o - flat_r, 'fro')


def batch_frobenius_norm(X):
    return np.linalg.norm(X.reshape(X.shape[0], -1), 'fro')


def compute_storage(N, r1, r2):
    """Storage in floats: core (N*r1*r2) + factor matrices (16*r1 + 8*r2)."""
    core_storage = N * r1 * r2
    factor_storage = N_SENSORS * r1 + N_FEATURES * r2
    original_storage = N * N_SENSORS * N_FEATURES
    compressed = core_storage + factor_storage
    return {
        'original': original_storage,
        'core': core_storage,
        'factors': factor_storage,
        'compressed': compressed,
        'compression_ratio': original_storage / compressed,
    }


# ──────────────────────────────────────────────────────────────────────────────
# EVALUATION
# ──────────────────────────────────────────────────────────────────────────────

def evaluate(clf, X_flat, y_true):
    t0 = time.time()
    y_pred = clf.predict(X_flat)
    pred_time = time.time() - t0

    acc = accuracy_score(y_true, y_pred)
    present = np.unique(y_true)
    _, _, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=present, average=None, zero_division=0)
    macro_f1 = f1.mean()
    weighted_f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    per_gas = {GAS_NAMES[g]: float(f1[i]) for i, g in enumerate(present)}

    return {
        'accuracy': acc,
        'macro_f1': macro_f1,
        'weighted_f1': weighted_f1,
        'per_gas_f1': per_gas,
        'pred_time': pred_time,
    }


# ──────────────────────────────────────────────────────────────────────────────
# PLOTS
# ──────────────────────────────────────────────────────────────────────────────

def plot_singular_values(s1, s2):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(range(1, len(s1) + 1), s1, 'o-', markersize=4)
    axes[0].set_title('Mode-1: Sensors (16 components)')
    axes[1].plot(range(1, len(s2) + 1), s2, 'o-', markersize=4, color='orange')
    axes[1].set_title('Mode-2: Features (8 components)')
    for ax in axes:
        ax.set_xlabel('Component index')
        ax.set_ylabel('Singular value')
        ax.set_yscale('log')
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('singular_values.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: singular_values.png")


def plot_accuracy_vs_rank(all_results, raw_linear_macro):
    r1_vals = list(range(1, N_SENSORS + 1))
    macro_f1s, compressions = [], []
    for r1 in r1_vals:
        key = f'r1={r1},r2={N_FEATURES},kernel=linear'
        if key in all_results:
            macro_f1s.append(all_results[key]['avg_macro_f1'])
            compressions.append(all_results[key]['storage']['compression_ratio'])
        else:
            macro_f1s.append(np.nan)
            compressions.append(np.nan)

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(r1_vals, macro_f1s, 'o-', color='blue', label='Macro-F1 (linear, r2=8)')
    ax1.axhline(y=raw_linear_macro, color='blue', linestyle=':', alpha=0.5,
                label=f'Raw linear ({raw_linear_macro:.4f})')
    ax1.set_xlabel('r1 (r2 fixed at 8)')
    ax1.set_ylabel('Avg Macro-F1', color='blue')
    ax1.tick_params(axis='y', labelcolor='blue')
    ax1.grid(True, alpha=0.3)
    ax1.set_xticks(r1_vals)

    ax2 = ax1.twinx()
    ax2.plot(r1_vals, compressions, 's--', color='red', label='Compression ratio')
    ax2.set_ylabel('Compression ratio', color='red')
    ax2.tick_params(axis='y', labelcolor='red')

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='lower left')

    plt.title('HOSVD: Accuracy vs r1 (r2=8, linear kernel)')
    plt.tight_layout()
    plt.savefig('accuracy_vs_rank.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: accuracy_vs_rank.png")


def plot_heatmap_r1_r2(all_results):
    r1_max, r2_max = N_SENSORS, N_FEATURES
    heatmap = np.full((r1_max, r2_max), np.nan)
    for r1 in range(1, r1_max + 1):
        for r2 in range(1, r2_max + 1):
            key = f'r1={r1},r2={r2},kernel=linear'
            if key in all_results:
                heatmap[r1 - 1, r2 - 1] = all_results[key]['avg_macro_f1']

    vmax = np.nanmax(heatmap)
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(heatmap, aspect='auto', origin='lower', cmap='viridis',
                   extent=[0.5, r2_max + 0.5, 0.5, r1_max + 0.5], vmin=0.0, vmax=vmax)
    ax.set_xlabel('r2 (feature components)')
    ax.set_ylabel('r1 (sensor components)')
    ax.set_title('HOSVD Macro-F1 Heatmap (Linear Kernel)')
    ax.set_xticks(range(1, r2_max + 1))
    ax.set_yticks(range(1, r1_max + 1))

    for r1 in range(1, r1_max + 1):
        for r2 in range(1, r2_max + 1):
            val = heatmap[r1 - 1, r2 - 1]
            if not np.isnan(val):
                color = 'white' if val < 0.6 * vmax else 'black'
                ax.text(r2, r1, f'{val:.3f}', ha='center', va='center',
                        fontsize=7, color=color)

    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Avg Macro-F1')
    plt.tight_layout()
    plt.savefig('accuracy_heatmap.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: accuracy_heatmap.png")


def plot_accuracy_by_batch(all_results, baseline_results, best_key, comp_key):
    raw_macro = [baseline_results['linear'][b]['macro_f1'] for b in TEST_BATCHES]
    best_macro = [all_results[best_key]['batch_results'][b]['macro_f1'] for b in TEST_BATCHES]
    comp_macro = [all_results[comp_key]['batch_results'][b]['macro_f1'] for b in TEST_BATCHES]

    x = np.arange(len(TEST_BATCHES))
    width = 0.25
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width, raw_macro, width, label='Raw Linear (128 feat)', color='blue', alpha=0.7)
    ax.bar(x, best_macro, width,
           label=f'Best HOSVD ({all_results[best_key]["core_size"]} feat)',
           color='green', alpha=0.7)
    ax.bar(x + width, comp_macro, width,
           label=f'HOSVD r1=7,r2=8 ({all_results[comp_key]["core_size"]} feat, '
                 f'{all_results[comp_key]["storage"]["compression_ratio"]:.2f}x)',
           color='orange', alpha=0.7)

    ax.set_xlabel('Test Batch')
    ax.set_ylabel('Macro-F1')
    ax.set_title('Macro-F1 by Test Batch: Raw vs HOSVD')
    ax.set_xticks(x)
    ax.set_xticklabels([f'Batch {b}' for b in TEST_BATCHES])
    ax.set_ylim(0, 1.05)
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig('accuracy_by_batch.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: accuracy_by_batch.png")


# ──────────────────────────────────────────────────────────────────────────────
# EXPERIMENT
# ──────────────────────────────────────────────────────────────────────────────

def run_experiment():
    print("=" * 70)
    print("LOADING DATA")
    print("=" * 70)
    batches = load_dataset()

    X_train = np.vstack([batches[b][0] for b in [1, 2]])
    y_train = np.hstack([batches[b][1] for b in [1, 2]])
    print(f"Training set: {X_train.shape[0]} samples")
    cnt = Counter(y_train)
    for g in range(1, 7):
        print(f"  {GAS_NAMES[g]}: {cnt.get(g, 0)}")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(
        X_train.reshape(X_train.shape[0], -1)).reshape(X_train.shape)

    X_test_scaled, y_test, n_test = {}, {}, {}
    for b in TEST_BATCHES:
        X, y = batches[b]
        X_test_scaled[b] = scaler.transform(X.reshape(X.shape[0], -1)).reshape(X.shape)
        y_test[b] = y
        n_test[b] = len(y)

    # ── BASELINE: raw SVM ──────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("BASELINE: Raw SVM (128 features)")
    print("=" * 70)

    X_train_flat = X_train_scaled.reshape(X_train.shape[0], -1)
    baseline_results = {}
    for kernel in KERNELS:
        clf = SVC(kernel=kernel, class_weight='balanced', degree=3, gamma='scale')
        t0 = time.time()
        clf.fit(X_train_flat, y_train)
        train_time = time.time() - t0

        results = {}
        for b in TEST_BATCHES:
            res = evaluate(clf, X_test_scaled[b].reshape(n_test[b], -1), y_test[b])
            res['train_time'] = train_time
            results[b] = res
            print(f"  {kernel:6s} Batch {b}: Acc={res['accuracy']:.4f}, "
                  f"Macro-F1={res['macro_f1']:.4f}, Weighted-F1={res['weighted_f1']:.4f}")
        baseline_results[kernel] = results

    # ── HOSVD + SVM: rank sweep ────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("HOSVD + SVM RANK SWEEP")
    print("=" * 70)

    all_results = {}
    singular_values_cache = {}

    for r1 in range(1, N_SENSORS + 1):
        for r2 in range(1, N_FEATURES + 1):
            core_size = r1 * r2
            if core_size >= N_SENSORS * N_FEATURES:
                continue

            U1, U2, core_train, s1, s2 = hosvd_fit(X_train_scaled, r1, r2)
            singular_values_cache[(r1, r2)] = (s1, s2)
            train_recon = relative_reconstruction_error(
                X_train_scaled, hosvd_reconstruct(core_train, U1, U2))

            core_test, test_recon, test_abs_recon, test_norm = {}, {}, {}, {}
            for b in TEST_BATCHES:
                core_test[b] = hosvd_transform(X_test_scaled[b], U1, U2)
                X_hat = hosvd_reconstruct(core_test[b], U1, U2)
                test_recon[b] = relative_reconstruction_error(X_test_scaled[b], X_hat)
                test_abs_recon[b] = absolute_reconstruction_error(X_test_scaled[b], X_hat)
                test_norm[b] = batch_frobenius_norm(X_test_scaled[b])

            core_train_flat = core_train.reshape(core_train.shape[0], -1)
            storage = compute_storage(X_train.shape[0], r1, r2)

            for kernel in KERNELS:
                clf = SVC(kernel=kernel, class_weight='balanced', degree=3, gamma='scale')
                t0 = time.time()
                clf.fit(core_train_flat, y_train)
                train_time = time.time() - t0

                batch_results = {}
                for b in TEST_BATCHES:
                    res = evaluate(clf, core_test[b].reshape(n_test[b], -1), y_test[b])
                    res.update({
                        'train_time': train_time,
                        'recon_error': test_recon[b],
                        'abs_recon_error': test_abs_recon[b],
                        'batch_norm': test_norm[b],
                    })
                    batch_results[b] = res

                avg_macro_f1 = np.mean([batch_results[b]['macro_f1'] for b in TEST_BATCHES])
                config_key = f"r1={r1},r2={r2},kernel={kernel}"
                all_results[config_key] = {
                    'r1': r1, 'r2': r2, 'kernel': kernel,
                    'core_size': core_size,
                    'storage': storage,
                    'train_recon_error': train_recon,
                    'avg_macro_f1': avg_macro_f1,
                    'batch_results': batch_results,
                }
                print(f"  r1={r1:2d}, r2={r2:2d} (core={core_size:3d}), {kernel:6s}: "
                      f"Avg Macro-F1={avg_macro_f1:.4f}, "
                      f"Compression={storage['compression_ratio']:.2f}x, "
                      f"TrainReconErr={train_recon:.4f}")

    # ── Best configuration, selected on batch 3 only ───────────────────────────
    best_key = max(all_results,
                   key=lambda k: all_results[k]['batch_results'][VAL_BATCH]['macro_f1'])
    best = all_results[best_key]
    comp_key = f'r1=7,r2={N_FEATURES},kernel=linear'
    rep = all_results[comp_key]
    raw = baseline_results['linear']

    # ── Plots ──────────────────────────────────────────────────────────────────
    _, s1_full, _ = np.linalg.svd(
        X_train_scaled.transpose(1, 0, 2).reshape(N_SENSORS, -1), full_matrices=False)
    _, s2_full, _ = np.linalg.svd(
        X_train_scaled.transpose(2, 0, 1).reshape(N_FEATURES, -1), full_matrices=False)
    plot_singular_values(s1_full, s2_full)

    raw_linear_macro = np.mean([raw[b]['macro_f1'] for b in TEST_BATCHES])
    plot_accuracy_vs_rank(all_results, raw_linear_macro)
    plot_heatmap_r1_r2(all_results)
    plot_accuracy_by_batch(all_results, baseline_results, best_key, comp_key)

    # ── SUMMARY ────────────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)

    print("\n--- Raw SVM baselines (128 features), averaged over batches 3-10 ---")
    for kernel in KERNELS:
        rk = baseline_results[kernel]
        print(f"  {kernel:6s}: Acc={np.mean([rk[b]['accuracy'] for b in TEST_BATCHES]):.4f}, "
              f"Macro-F1={np.mean([rk[b]['macro_f1'] for b in TEST_BATCHES]):.4f}, "
              f"Weighted-F1={np.mean([rk[b]['weighted_f1'] for b in TEST_BATCHES]):.4f}, "
              f"Train={rk[TEST_BATCHES[0]]['train_time']:.3f}s, "
              f"Pred={np.mean([rk[b]['pred_time'] for b in TEST_BATCHES])*1000:.1f}ms")

    print("\n--- Best HOSVD configuration (selected on batch 3) ---")
    print(f"  r1={best['r1']}, r2={best['r2']} (core={best['core_size']} features)")
    print(f"  Kernel: {best['kernel']}")
    print(f"  Batch 3 Macro-F1 (selection): {best['batch_results'][VAL_BATCH]['macro_f1']:.4f}")
    print(f"  Avg Macro-F1 over batches 3-10: {best['avg_macro_f1']:.4f}")
    print(f"  Compression ratio: {best['storage']['compression_ratio']:.2f}x")
    print(f"  Train reconstruction error: {best['train_recon_error']:.4f}")

    # ── MEASURES TABLE (r1=7, r2=8, linear) ────────────────────────────────────
    print("\n" + "=" * 70)
    print(f"MEASURES TABLE (r1=7, r2={N_FEATURES}, linear kernel)")
    print("=" * 70)

    st = rep['storage']
    raw_feat = N_SENSORS * N_FEATURES
    print(f"\n{'Metric':<35} {'Raw (' + str(raw_feat) + ')':<15} "
          f"{'HOSVD (' + str(rep['core_size']) + ')':<15} {'Delta':<10}")
    print("-" * 75)
    print(f"{'Core features':<35} {raw_feat:<15} {rep['core_size']:<15} "
          f"{rep['core_size'] - raw_feat:<10}")
    print(f"{'Compression ratio':<35} {'1.00x':<15} {st['compression_ratio']:<15.2f}"
          f"{st['compression_ratio'] - 1:+.2f}x")
    print(f"{'Storage (floats)':<35} {st['original']:<15,} {st['compressed']:<15,} "
          f"{(st['compressed'] - st['original']) / st['original'] * 100:+.1f}%")
    print(f"{'  - Core':<35} {'-':<15} {st['core']:<15,}")
    print(f"{'  - Factor matrices':<35} {'-':<15} {st['factors']:<15,}")

    def avg(d, key):
        return np.mean([d[b][key] for b in TEST_BATCHES])

    raw_acc, hos_acc = avg(raw, 'accuracy'), avg(rep['batch_results'], 'accuracy')
    raw_mf, hos_mf = avg(raw, 'macro_f1'), avg(rep['batch_results'], 'macro_f1')
    raw_wf, hos_wf = avg(raw, 'weighted_f1'), avg(rep['batch_results'], 'weighted_f1')
    raw_tt = raw[TEST_BATCHES[0]]['train_time']
    hos_tt = rep['batch_results'][TEST_BATCHES[0]]['train_time']
    raw_pt = avg(raw, 'pred_time')
    hos_pt = avg(rep['batch_results'], 'pred_time')

    print(f"{'Avg Accuracy':<35} {raw_acc:<15.4f} {hos_acc:<15.4f} {hos_acc - raw_acc:+.4f}")
    print(f"{'Avg Macro-F1':<35} {raw_mf:<15.4f} {hos_mf:<15.4f} {hos_mf - raw_mf:+.4f}")
    print(f"{'Avg Weighted-F1':<35} {raw_wf:<15.4f} {hos_wf:<15.4f} {hos_wf - raw_wf:+.4f}")
    print(f"{'Train time (s)':<35} {raw_tt:<15.3f} {hos_tt:<15.3f} {hos_tt / raw_tt:.2f}x")
    print(f"{'Pred time (ms)':<35} {raw_pt * 1000:<15.1f} {hos_pt * 1000:<15.1f} "
          f"{raw_pt / hos_pt:.2f}x faster")
    print(f"{'Train reconstruction error':<35} {'-':<15} {rep['train_recon_error']:<15.4f}")
    print(f"{'Avg test reconstruction error':<35} {'-':<15} "
          f"{avg(rep['batch_results'], 'recon_error'):<15.4f}")

    # ── PER-BATCH TABLE ────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("PER-BATCH: RECONSTRUCTION ERROR + MACRO-F1")
    print("=" * 70)
    print(f"\n{'Batch':<6} {'N':<6} {'||T||_F':<10} {'||T-T^||_F':<12} {'Rel Err':<10} "
          f"{'Raw Macro-F1':<14} {'HOSVD Macro-F1':<15} {'Delta':<8}")
    print("-" * 95)
    for b in TEST_BATCHES:
        r, h = raw[b], rep['batch_results'][b]
        print(f"{b:<6} {n_test[b]:<6d} {h['batch_norm']:<10.1f} {h['abs_recon_error']:<12.1f} "
              f"{h['recon_error']:<10.4f} {r['macro_f1']:<14.4f} {h['macro_f1']:<15.4f} "
              f"{h['macro_f1'] - r['macro_f1']:+.4f}")

    # ── KERNEL COMPARISON (r1=7, r2=8) ─────────────────────────────────────────
    print("\n" + "=" * 70)
    print(f"KERNEL COMPARISON: RAW vs HOSVD (r1=7, r2={N_FEATURES})")
    print("=" * 70)
    print(f"\n{'Kernel':<8} {'Raw Macro-F1':<14} {'HOSVD Macro-F1':<16} {'Delta':<8} "
          f"{'Raw W-F1':<10} {'HOSVD W-F1':<11} {'Raw Acc':<10} {'HOSVD Acc':<10}")
    print("-" * 95)
    for kernel in KERNELS:
        rk = baseline_results[kernel]
        hk = all_results[f'r1=7,r2={N_FEATURES},kernel={kernel}']['batch_results']
        rm, hm = avg(rk, 'macro_f1'), avg(hk, 'macro_f1')
        print(f"{kernel:<8} {rm:<14.4f} {hm:<16.4f} {hm - rm:+.4f} "
              f"{avg(rk, 'weighted_f1'):<10.4f} {avg(hk, 'weighted_f1'):<11.4f} "
              f"{avg(rk, 'accuracy'):<10.4f} {avg(hk, 'accuracy'):<10.4f}")

    # ── CONCLUSION (numbers from this run) ─────────────────────────────────────
    print("\n" + "=" * 70)
    print("CONCLUSION (generated from this run)")
    print("=" * 70)
    print(f"""
Using r1=7, r2={N_FEATURES}, the linear SVM uses {rep['core_size']} features instead of
{raw_feat}, a storage reduction to {st['compressed']:,} from {st['original']:,} floats
({st['compression_ratio']:.2f}x compression). Average macro-F1 over batches 3-10 goes from
{raw_mf:.4f} (raw) to {hos_mf:.4f} (HOSVD), a change of {hos_mf - raw_mf:+.4f}.

Per-batch HOSVD macro-F1: """ + ", ".join(
        f"batch {b}: {rep['batch_results'][b]['macro_f1']:.3f}" for b in TEST_BATCHES) + f"""

Test-batch relative reconstruction error ranges from
{min(rep['batch_results'][b]['recon_error'] for b in TEST_BATCHES):.3f} to
{max(rep['batch_results'][b]['recon_error'] for b in TEST_BATCHES):.3f}.
Compare how F1 changes across batches with how reconstruction error changes
before drawing a conclusion about drift.
""")

    # ── LIMITS ─────────────────────────────────────────────────────────────────
    print("=" * 70)
    print("LIMITS")
    print("=" * 70)
    print("""
1. Small test batches: some batches have few samples, so per-gas F1 is noisy.
2. Single temporal split: train on batches 1-2, test on 3-10. No cross-validation.
3. Rank selection: the best configuration is chosen on batch 3, but batch 3 is
   still included in the reported averages.
4. No PCA baseline: a same-feature-count PCA comparison is needed to attribute
   gains to tensor structure.
5. Single dataset: UCI Gas Sensor Drift (ID 224) only.
6. Linear kernel is the primary comparison because HOSVD is a linear projection.
7. Relative reconstruction error uses each batch's own norm as the denominator,
   so compare it together with the absolute error.
""")

    return {
        'baseline': baseline_results,
        'hosvd': all_results,
        'best_key': best_key,
        'singular_values': singular_values_cache,
    }


if __name__ == '__main__':
    results = run_experiment()