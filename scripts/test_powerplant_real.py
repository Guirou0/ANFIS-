from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.anfis_core import ANFIS


def metrics_reg(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mse = np.mean((y_true - y_pred) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(y_true - y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-12))) * 100
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2) + 1e-12
    r2 = 1 - ss_res / ss_tot
    return {
        "mse": float(mse),
        "rmse": float(rmse),
        "mae": float(mae),
        "mape": float(mape),
        "r2": float(r2),
    }


def run_experiment(dataset_path: Path, output_dir: Path, seed: int) -> dict:
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset nao encontrado: {dataset_path}")

    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_excel(dataset_path).dropna().reset_index(drop=True)
    X_all = df.iloc[:, :-1].values.astype(float)
    Y_all = df.iloc[:, -1].values.astype(float)

    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X_all))

    n = len(X_all)
    n_train = int(0.70 * n)
    n_val = int(0.15 * n)

    train_idx = idx[:n_train]
    val_idx = idx[n_train : n_train + n_val]
    test_idx = idx[n_train + n_val :]

    X_train_raw, Y_train_raw = X_all[train_idx], Y_all[train_idx]
    X_val_raw, Y_val_raw = X_all[val_idx], Y_all[val_idx]
    X_test_raw, Y_test_raw = X_all[test_idx], Y_all[test_idx]

    x_mean = X_train_raw.mean(axis=0)
    x_std = X_train_raw.std(axis=0) + 1e-12
    y_mean = Y_train_raw.mean()
    y_std = Y_train_raw.std() + 1e-12

    def x_scale(x: np.ndarray) -> np.ndarray:
        return (x - x_mean) / x_std

    def y_scale(y: np.ndarray) -> np.ndarray:
        return (y - y_mean) / y_std

    def y_inverse(y_scaled: np.ndarray) -> np.ndarray:
        return y_scaled * y_std + y_mean

    X_train = x_scale(X_train_raw)
    X_val = x_scale(X_val_raw)
    Y_train = y_scale(Y_train_raw)
    Y_val = y_scale(Y_val_raw)

    search_space = [
        {"mfs": [2, 2, 2, 2], "ridge": 1e-6},
        {"mfs": [3, 3, 3, 3], "ridge": 1e-6},
        {"mfs": [3, 2, 2, 2], "ridge": 1e-5},
        {"mfs": [4, 2, 2, 2], "ridge": 1e-5},
    ]

    best_cfg = None
    best_val_rmse = float("inf")

    for cfg in search_space:
        nr = [[X_train[:, i].min(), X_train[:, i].max()] for i in range(X_train.shape[1])]
        model = ANFIS(cfg["mfs"], nr, random_state=seed)
        model.train(
            X_train,
            Y_train,
            epochs=60,
            lr=0.03,
            decay=0.995,
            use_lstsq=True,
            verbose=False,
            val_data=(X_val, Y_val),
            early_stopping=True,
            patience=10,
            ridge=cfg["ridge"],
        )

        val_pred = y_inverse(model.predict(X_val))
        val_rmse = metrics_reg(Y_val_raw, val_pred)["rmse"]
        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            best_cfg = cfg

    if best_cfg is None:
        raise RuntimeError("Falha na busca de hiperparametros: best_cfg vazio.")

    X_dev_raw = np.vstack([X_train_raw, X_val_raw])
    Y_dev_raw = np.concatenate([Y_train_raw, Y_val_raw])

    x_mean = X_dev_raw.mean(axis=0)
    x_std = X_dev_raw.std(axis=0) + 1e-12
    y_mean = Y_dev_raw.mean()
    y_std = Y_dev_raw.std() + 1e-12

    X_dev = (X_dev_raw - x_mean) / x_std
    Y_dev = (Y_dev_raw - y_mean) / y_std
    X_test = (X_test_raw - x_mean) / x_std

    nr_final = [[X_dev[:, i].min(), X_dev[:, i].max()] for i in range(X_dev.shape[1])]
    anfis = ANFIS(best_cfg["mfs"], nr_final, random_state=seed)
    history = anfis.train(
        X_dev,
        Y_dev,
        epochs=120,
        lr=0.03,
        decay=0.997,
        use_lstsq=True,
        verbose=True,
        val_data=None,
        early_stopping=False,
        ridge=best_cfg["ridge"],
    )

    pred_test = anfis.predict(X_test) * y_std + y_mean
    test_metrics = metrics_reg(Y_test_raw, pred_test)

    # Export model state in both binary and json formats.
    model_pkl = output_dir / "anfis_model_state.pkl"
    model_json = output_dir / "anfis_model_state.json"
    anfis.export_model(model_pkl)
    anfis.export_model(model_json)

    # Proof artifact: predictions on hold-out test split.
    pred_df = pd.DataFrame(
        {
            "y_real": Y_test_raw,
            "y_pred": pred_test,
            "abs_error": np.abs(Y_test_raw - pred_test),
        }
    )
    pred_csv = output_dir / "test_predictions.csv"
    pred_df.to_csv(pred_csv, index=False)

    metadata = {
        "run_at": datetime.now(UTC).isoformat(),
        "dataset": str(dataset_path),
        "seed": seed,
        "n_samples": int(len(X_all)),
        "split": {"train": int(len(train_idx)), "val": int(len(val_idx)), "test": int(len(test_idx))},
        "best_cfg": best_cfg,
        "best_val_rmse": float(best_val_rmse),
        "metrics_test": test_metrics,
        "scaler": {
            "x_mean": x_mean.tolist(),
            "x_std": x_std.tolist(),
            "y_mean": float(y_mean),
            "y_std": float(y_std),
        },
        "artifacts": {
            "model_pkl": str(model_pkl),
            "model_json": str(model_json),
            "predictions_csv": str(pred_csv),
        },
        "history": {
            "epochs_ran": len(history.get("epoch", [])),
            "best_train_loss": float(min(history.get("train_loss", [float("inf")]))),
        },
    }

    metadata_path = output_dir / "run_metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Teste real do ANFIS com Folds5x2_pp.xlsx e exportacao de modelo.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("Folds5x2_pp.xlsx"),
        help="Caminho para o dataset Excel.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("build/anfis_real_test"),
        help="Diretorio para salvar artefatos do teste.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed para reproducibilidade.",
    )
    args = parser.parse_args()

    metadata = run_experiment(args.dataset, args.output_dir, args.seed)

    print("\n=== TESTE REAL CONCLUIDO ===")
    print(f"Dataset: {metadata['dataset']}")
    print(f"Best cfg: {metadata['best_cfg']}")
    print("Metricas no teste:")
    for k, v in metadata["metrics_test"].items():
        if k == "mape":
            print(f"  {k.upper()}: {v:.2f}%")
        else:
            print(f"  {k.upper()}: {v:.4f}")
    print("Arquivos gerados:")
    for _, p in metadata["artifacts"].items():
        print(f"  - {p}")
    print(f"  - {args.output_dir / 'run_metadata.json'}")


if __name__ == "__main__":
    main()
