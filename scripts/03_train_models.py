"""Train, calibrate, benchmark, and export heuristic models to data/processed/models/."""

from __future__ import annotations

import argparse

from src.ml.train import train_and_export_all_models


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and export Phase 2 heuristic models.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=35)
    args = parser.parse_args()

    summary = train_and_export_all_models(seed=args.seed, mlp_epochs=args.epochs)

    print("=== Trained & Exported Model Summary (Validation set_b_val & MovingAI OOD) ===")
    header = (
        f"{'Model':<22} {'Train':<14} {'Back':<7} {'py_us':>7} {'np_us':>7} "
        f"{'ValRMSE':>8} {'ValMAE':>7} {'ValMed%':>8} {'OOD_Med%':>9} {'eps_q95':>8} {'N_SV':>6}"
    )
    print(header)
    print("-" * len(header))
    for rec in summary["models"]:
        vm = rec["val_metrics"]
        om = rec["ood_metrics"]
        nsv = str(rec["n_sv"]) if "n_sv" in rec else "-"
        print(
            f"{rec['stem']:<22} {rec['train_split']:<14} {rec['selected_backend']:<7} "
            f"{rec['python_us']:>7.3f} {rec['numpy_us']:>7.3f} "
            f"{vm['rmse']:>8.3f} {vm['mae']:>7.3f} {vm['median_rel_err_pct']:>7.2f}% "
            f"{om['median_rel_err_pct']:>8.2f}% {vm['eps_q95']:>8.3f} {nsv:>6}"
        )

    print("\n=== Bias-Variance Learning Curves (RMSE & Val Median Rel%) ===")
    for model_name, pts in summary["learning_curves"].items():
        print(f"Model: {model_name}")
        for pt in pts:
            print(
                f"  n={int(pt['train_size']):>6d} -> train_rmse={pt['train_rmse']:.3f}, "
                f"val_rmse={pt['val_rmse']:.3f}, val_med_rel={pt['val_med_rel_pct']:.2f}%"
            )


if __name__ == "__main__":
    main()
