"""
Python entry point that reuses the C++ LinearRegression implementation via pybind11.
"""

import csv
import sys
from pathlib import Path
from typing import List, Tuple

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "common_linear_regression.csv"
# Ensure pybind module is discoverable
BUILD_DIR = ROOT / "build"
if str(BUILD_DIR) not in sys.path:
    sys.path.insert(0, str(BUILD_DIR))

import shared_c_ext 


def load_dataset(csv_path: Path = DATA_PATH) -> Tuple[List[List[float]], List[float]]:
    X: List[List[float]] = []
    y: List[float] = []
    with csv_path.open(newline="") as f:
        reader = csv.reader(f)
        next(reader, None)  # header
        for row in reader:
            if len(row) < 2:
                continue
            *features, target = map(float, row)
            X.append(features)
            y.append(target)
    if not X:
        raise ValueError(f"No rows parsed from {csv_path}")
    return X, y


def mse(y_true: List[float], y_pred: List[float]) -> float:
    if len(y_true) != len(y_pred):
        raise ValueError("MSE: size mismatch")
    return sum((a - b) ** 2 for a, b in zip(y_true, y_pred)) / len(y_true)


def r2_score(y_true: List[float], y_pred: List[float]) -> float:
    if len(y_true) != len(y_pred):
        raise ValueError("R2: size mismatch")
    mean = sum(y_true) / len(y_true)
    ss_tot = sum((v - mean) ** 2 for v in y_true)
    if ss_tot == 0:
        return 1.0
    ss_res = sum((a - b) ** 2 for a, b in zip(y_true, y_pred))
    return 1.0 - ss_res / ss_tot


def run_linear_regression():
    X, y = load_dataset()
    model = shared_c_ext.LinearRegression(fit_intercept=True)
    model.fit(X, y)
    preds = model.predict(X)
    coeffs = model.coefficients()
    # Column stats with C++ math helpers
    col_stats = []
    if X:
        n_features = len(X[0])
        for fi in range(n_features):
            col = [row[fi] for row in X]
            col_stats.append({
                "mean": shared_c_ext.mean(col),
                "median": shared_c_ext.median(col),
                "mode": shared_c_ext.mode(col),
            })
    return {
        "coefficients": coeffs,
        "predictions": preds,
        "y_true": y,
        "mse": mse(y, preds),
        "r2": r2_score(y, preds),
        "model": model,
        "col_stats": col_stats,
    }


def main():
    print("Python Linear Regression via C++ DLL\n")
    print(f"Dataset: {DATA_PATH}")

    results = run_linear_regression()
    coeffs = results["coefficients"]
    preds = results["predictions"]
    y_true = results["y_true"]
    model = results["model"]
    col_stats = results["col_stats"]

    print("\nCoefficients (intercept first):")
    for idx, c in enumerate(coeffs):
        print(f"  c{idx}: {c}")

    print("\nPredictions on training set:")
    for i, (pred, true_val) in enumerate(zip(preds, y_true), start=1):
        print(f"  Row {i}: predicted={pred:.4f}, actual={true_val}")

    if col_stats:
        print("\nFeature stats (using C++ Math helpers):")
        for idx, stats in enumerate(col_stats):
            print(f"  Feature {idx}: mean={stats['mean']}, median={stats['median']}, mode={stats['mode']}")

    print("\nMetrics:")
    print(f"  MSE = {results['mse']:.6f}")
    print(f"  R^2 = {results['r2']:.6f}")

    # One extra prediction
    holdout = [[11.0, 9.0]]
    future_pred = model.predict(holdout)[0]
    print(f"\nPrediction for [11, 9]: {future_pred:.4f}")


if __name__ == "__main__":
    main()
