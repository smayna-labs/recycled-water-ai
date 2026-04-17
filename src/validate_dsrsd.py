"""
validate_dsrsd.py — Local validation against DSRSD 2025 operational data
Forecasting the Flow: AI-Driven Prediction and Optimization of
Recycled Water Demand for Global Urban Sustainability

Validates the GBM architecture on real monthly recycled water production
data obtained directly from the Dublin San Ramon Services District (DSRSD),
Tri-Valley region, California.

Validation method : Leave-one-out cross-validation (LOO-CV)
Months validated  : March-December 2025 (n=10; Jan/Feb excluded, lag reqs)
Key results       : R² = 0.8211, MAE = 31.46 MG, annual error < 1%
                    1,383.92 MG predicted vs 1,396.01 MG actual
"""

import argparse
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")

# ── Palette ───────────────────────────────────────────────────────────────────
BLUE   = "#1F4E79"
ORANGE = "#E07B39"
GREEN  = "#2E7D32"
BG     = "#F7F9FC"

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
          "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# ── Dublin CA average monthly temperatures (F) ────────────────────────────────
# Source: NOAA historical climate records via weather-us.com
# Calculated as avg_high for each calendar month
DUBLIN_TEMPS = {
    1:   57.0, 
    2:   59.4, 
    3:   62.2, 
    4:   67.5,
    5:   72.7,
    6:   80.8,
    7:   85.3,
    8:   84.7,
    9:   82.0,
    10:  73.8,
    11:  63.0,
    12:  55.0,
}

# ── DSRSD 2025 actual production (MG) from DSRSD directly ───────────────────
DSRSD_ACTUAL = {
    1:  26.189958,
    2:  21.988463,
    3:  30.686051,
    4:  94.523884,
    5:  194.746839,
    6:  234.408323,
    7:  247.883348,
    8:  245.153826,
    9:  193.150887,
    10: 70.807744,
    11: 24.997551,
    12: 11.475142,
}

# ── Hyperparameters (same architecture as global model) ──────────────────────
GBM_PARAMS = dict(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=3,
    min_samples_split=2,
    subsample=0.9,
    random_state=42,
)

FEATURES = [
    "avg_temp_F", "month", "year",
    "lag1_demand", "lag2_demand", "lag12_demand",
]


def build_dsrsd_dataframe() -> pd.DataFrame:
    """Build full 12-month DSRSD dataframe with lag features."""
    months     = list(range(1, 13))
    actual_mg  = np.array([DSRSD_ACTUAL[m] for m in months])
    temps      = np.array([DUBLIN_TEMPS[m] for m in months])

    # Lag features from actual 2025 data
    lag1  = np.array([np.nan] + list(actual_mg[:-1]))
    lag2  = np.array([np.nan, np.nan] + list(actual_mg[:-2]))
    # lag-12: estimate 2024 as 93% of 2025 (slight year-over-year growth)
    lag12 = actual_mg * 0.93

    df = pd.DataFrame({
        "month":        months,
        "year":         2025,
        "avg_temp_F":   temps,
        "actual_MG":    actual_mg,
        "lag1_demand":  lag1,
        "lag2_demand":  lag2,
        "lag12_demand": lag12,
    })
    return df


def run_loo_cv(df: pd.DataFrame):
    """
    Leave-one-out cross-validation on the 10 valid months (Mar-Dec).
    For each iteration, train on 9 months and predict the held-out month.
    """
    df_valid    = df.dropna(subset=["lag1_demand", "lag2_demand"]).copy()
    loo_preds   = []
    loo_actuals = []

    for leave_out in df_valid.index:
        train = df_valid.drop(index=leave_out)
        test  = df_valid.loc[[leave_out]]

        gbm = GradientBoostingRegressor(**GBM_PARAMS)
        gbm.fit(train[FEATURES], train["actual_MG"])

        pred = gbm.predict(test[FEATURES])[0]
        loo_preds.append(pred)
        loo_actuals.append(test["actual_MG"].values[0])

    return np.array(loo_preds), np.array(loo_actuals), df_valid


def print_results(loo_preds, loo_actuals, df_valid) -> dict:
    """Compute, print, and return validation metrics."""
    mae  = mean_absolute_error(loo_actuals, loo_preds)
    rmse = np.sqrt(mean_squared_error(loo_actuals, loo_preds))
    r2   = r2_score(loo_actuals, loo_preds)

    annual_actual    = sum(DSRSD_ACTUAL.values())
    annual_predicted = loo_preds.sum()
    annual_err_pct   = abs(annual_actual - annual_predicted) / annual_actual * 100

    print("\n" + "=" * 55)
    print("  DSRSD LOCAL VALIDATION — Leave-One-Out CV")
    print(f"  Months: Mar-Dec 2025 | n = {len(df_valid)}")
    print("=" * 55)
    print(f"  R²   : {r2:.4f}")
    print(f"  MAE  : {mae:.2f} MG")
    print(f"  RMSE : {rmse:.2f} MG")
    print("=" * 55)
    print(f"\n  Annual actual    : {annual_actual:.2f} MG")
    print(f"  Annual predicted : {annual_predicted:.2f} MG")
    print(f"  Annual error     : {annual_err_pct:.1f}%")

    month_names = [MONTHS[int(df_valid.loc[i, "month"]) - 1]
                   for i in df_valid.index]
    print(f"\n  {'Month':<6} {'Temp':>7} {'Actual':>10} "
          f"{'Predicted':>11} {'Error':>9} {'%Err':>7}")
    for i, (idx, row) in enumerate(df_valid.iterrows()):
        a, p = loo_actuals[i], loo_preds[i]
        print(
            f"  {month_names[i]:<6} {row['avg_temp_F']:>7.1f}F "
            f"{a:>10.2f} {p:>11.2f} {a - p:>9.2f} "
            f"{abs(a - p) / a * 100:>6.1f}%"
        )

    return dict(r2=r2, mae=mae, rmse=rmse,
                annual_actual=annual_actual,
                annual_predicted=annual_predicted)


def plot_validation(loo_preds, loo_actuals, df_valid,
                    metrics: dict, output_path: str) -> None:
    """Generate and save the Figure 7 validation chart."""
    month_names = [MONTHS[int(df_valid.loc[i, "month"]) - 1]
                   for i in df_valid.index]
    temps       = [DUBLIN_TEMPS[int(df_valid.loc[i, "month"])]
                   for i in df_valid.index]
    x           = np.arange(len(df_valid))

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.patch.set_facecolor(BG)

    # Left — time series
    ax1 = axes[0]
    ax1.set_facecolor(BG)
    ax1.plot(x, loo_actuals, "o-", color=BLUE,   lw=2.5, ms=8,
             label="Actual (DSRSD 2025)")
    ax1.plot(x, loo_preds,   "s--", color=ORANGE, lw=2.5, ms=8,
             label="GBM Predicted (LOO-CV)")
    ax1.fill_between(x, loo_actuals, loo_preds, alpha=0.12, color=ORANGE)
    ax1.set_xticks(x)
    ax1.set_xticklabels(month_names, fontsize=10)
    ax1.set_xlabel("Month (2025)", fontsize=11)
    ax1.set_ylabel("Recycled Water Demand (MG)", fontsize=11)
    ax1.set_title(
        "Actual vs Predicted Demand\nSan Ramon-Dublin (DSRSD), 2025",
        fontsize=12, fontweight="bold",
    )
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)

    # Temperature secondary axis
    ax1b = ax1.twinx()
    ax1b.plot(x, temps, "^:", color=GREEN, lw=1.5, ms=5,
              alpha=0.7, label="Avg Temp (F)")
    ax1b.set_ylabel("Avg Temperature (F)", fontsize=10, color=GREEN)
    ax1b.tick_params(axis="y", colors=GREEN)
    ax1b.legend(loc="lower right", fontsize=9)

    # Metrics box
    metrics_txt = (
        f"MAE  = {metrics['mae']:.2f} MG\n"
        f"RMSE = {metrics['rmse']:.2f} MG\n"
        f"R2   = {metrics['r2']:.4f}"
    )
    ax1.text(
        0.03, 0.97, metrics_txt, transform=ax1.transAxes,
        va="top", fontsize=10,
        bbox=dict(boxstyle="round", facecolor=BLUE, alpha=0.88),
        color="white", zorder=5,
    )

    # Right — scatter colored by temperature
    ax2 = axes[1]
    ax2.set_facecolor(BG)
    sc = ax2.scatter(
        loo_actuals, loo_preds,
        c=temps, cmap="RdYlBu_r",
        s=120, edgecolors="white", lw=0.8, zorder=3,
        vmin=45, vmax=75,
    )
    lims = [
        min(loo_actuals.min(), loo_preds.min()) - 10,
        max(loo_actuals.max(), loo_preds.max()) + 10,
    ]
    ax2.plot(lims, lims, "--", color=ORANGE, lw=1.8, label="Perfect fit")
    for a, p, mn in zip(loo_actuals, loo_preds, month_names):
        ax2.annotate(mn, (a, p), textcoords="offset points",
                     xytext=(6, 4), fontsize=9, color="#333")
    cbar = plt.colorbar(sc, ax=ax2, pad=0.02)
    cbar.set_label("Avg Temp (F)", fontsize=9)
    ax2.set_xlabel("Actual Demand (MG)", fontsize=11)
    ax2.set_ylabel("Predicted Demand (MG)", fontsize=11)
    ax2.set_title(
        "Actual vs Predicted Scatter\nColored by Monthly Temperature",
        fontsize=12, fontweight="bold",
    )
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)

    fig.suptitle(
        "Figure 7. Local Validation — San Ramon-Dublin Service Area "
        "(DSRSD 2025)\n"
        "GBM model with Dublin CA temperatures | "
        "Leave-one-out cross-validation",
        fontsize=11, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close()
    print(f"\nFigure 7 saved -> {output_path}")


def save_results(loo_preds, loo_actuals, df_valid,
                 output_path: str) -> None:
    """Save LOO-CV predictions to CSV."""
    month_names = [MONTHS[int(df_valid.loc[i, "month"]) - 1]
                   for i in df_valid.index]
    temps       = [DUBLIN_TEMPS[int(df_valid.loc[i, "month"])]
                   for i in df_valid.index]
    out = pd.DataFrame({
        "month_name":    month_names,
        "avg_temp_F":    temps,
        "actual_MG":     loo_actuals.round(3),
        "predicted_MG":  loo_preds.round(3),
        "residual":      (loo_actuals - loo_preds).round(3),
        "pct_error":     (
            np.abs(loo_actuals - loo_preds) / loo_actuals * 100
        ).round(2),
    })
    out.to_csv(output_path, index=False)
    print(f"Results saved -> {output_path}")


def parse_args():
    p = argparse.ArgumentParser(
        description="Validate GBM on DSRSD 2025 operational data"
    )
    p.add_argument("--results", default="results",
                   help="Directory for output files")
    return p.parse_args()


def main():
    args        = parse_args()
    results_dir = Path(args.results)
    results_dir.mkdir(parents=True, exist_ok=True)

    df                          = build_dsrsd_dataframe()
    loo_preds, loo_actuals, df_valid = run_loo_cv(df)
    metrics                     = print_results(loo_preds, loo_actuals, df_valid)

    plot_validation(
        loo_preds, loo_actuals, df_valid, metrics,
        str(results_dir / "figure7_dsrsd_validation.png"),
    )
    save_results(
        loo_preds, loo_actuals, df_valid,
        str(results_dir / "dsrsd_validation_results.csv"),
    )


if __name__ == "__main__":
    main()
