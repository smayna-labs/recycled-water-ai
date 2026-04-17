"""
pipeline.py — End-to-end pipeline runner
Forecasting the Flow: AI-Driven Prediction and Optimization of
Recycled Water Demand for Global Urban Sustainability

Runs all three stages in sequence:
    1. train.py         — global GBM model
    2. validate_dsrsd.py — DSRSD local validation
    3. optimize.py      — sector-level allocation optimization

Usage:
    python src/pipeline.py
    python src/pipeline.py --supply 0.75 --results my_results/
"""

import argparse
import sys
import time
from pathlib import Path

# Add src to path so imports work when called from repo root
sys.path.insert(0, str(Path(__file__).parent))

from train import (
    load_data, engineer_features, split_data,
    train_model, evaluate, climate_scenario,
    plot_results, save_predictions,
)
from validate_dsrsd import (
    build_dsrsd_dataframe, run_loo_cv,
    print_results, plot_validation, save_results,
)
from optimize import run_from_predictions


def banner(title: str) -> None:
    width = 60
    print("\n" + "=" * width)
    print(f"  {title}")
    print("=" * width)


def parse_args():
    p = argparse.ArgumentParser(
        description="Run full recycled water AI pipeline"
    )
    p.add_argument(
        "--data",
        default="data/global_recycled_water_full_dataset_rounded.csv",
        help="Path to global dataset CSV",
    )
    p.add_argument(
        "--results", default="results",
        help="Directory for all output files",
    )
    p.add_argument(
        "--supply", type=float, default=0.80,
        help="Supply fraction for optimization (default: 0.80)",
    )
    p.add_argument(
        "--skip-dsrsd", action="store_true",
        help="Skip DSRSD local validation",
    )
    p.add_argument(
        "--skip-optimize", action="store_true",
        help="Skip optimization stage",
    )
    return p.parse_args()


def main():
    args        = parse_args()
    results_dir = Path(args.results)
    results_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.time()

    # ── Stage 1: Global GBM Model ─────────────────────────────────────────────
    banner("STAGE 1 — Global GBM Model Training & Evaluation")
    df, le              = engineer_features(load_data(args.data))
    train_df, test_df   = split_data(df)
    gbm                 = train_model(train_df)
    metrics             = evaluate(gbm, train_df, test_df)
    y_pred_warm         = climate_scenario(gbm, test_df)

    plot_results(
        test_df, metrics, y_pred_warm,
        str(results_dir / "gbm_results.png"),
    )
    predictions_csv = str(results_dir / "gbm_predictions.csv")
    save_predictions(test_df, metrics["y_pred_test"], predictions_csv)

    # ── Stage 2: DSRSD Local Validation ──────────────────────────────────────
    if not args.skip_dsrsd:
        banner("STAGE 2 — DSRSD Local Validation (LOO-CV)")
        df_dsrsd                            = build_dsrsd_dataframe()
        loo_preds, loo_actuals, df_valid    = run_loo_cv(df_dsrsd)
        dsrsd_metrics                       = print_results(
            loo_preds, loo_actuals, df_valid
        )
        plot_validation(
            loo_preds, loo_actuals, df_valid, dsrsd_metrics,
            str(results_dir / "figure7_dsrsd_validation.png"),
        )
        save_results(
            loo_preds, loo_actuals, df_valid,
            str(results_dir / "dsrsd_validation_results.csv"),
        )
    else:
        print("\nStage 2 skipped (--skip-dsrsd)")

    # ── Stage 3: Optimization ─────────────────────────────────────────────────
    if not args.skip_optimize:
        banner("STAGE 3 — Sector Allocation Optimization")
        run_from_predictions(predictions_csv, args.supply, args.results)
    else:
        print("\nStage 3 skipped (--skip-optimize)")

    # ── Summary ───────────────────────────────────────────────────────────────
    elapsed = time.time() - t_start
    banner("PIPELINE COMPLETE")
    print(f"  Global R2    : {metrics['r2']:.4f}")
    print(f"  Global MAE   : {metrics['mae']:.2f} MG")
    print(f"  Global RMSE  : {metrics['rmse']:.2f} MG")
    if not args.skip_dsrsd:
        print(f"  DSRSD R2     : {dsrsd_metrics['r2']:.4f}")
        print(f"  DSRSD MAE    : {dsrsd_metrics['mae']:.2f} MG")
        annual_err = abs(
            dsrsd_metrics["annual_actual"] - dsrsd_metrics["annual_predicted"]
        ) / dsrsd_metrics["annual_actual"] * 100
        print(f"  Annual error : {annual_err:.1f}%")
    print(f"  Output dir   : {results_dir.resolve()}")
    print(f"  Elapsed      : {elapsed:.1f}s")
    print("=" * 60)


if __name__ == "__main__":
    main()
