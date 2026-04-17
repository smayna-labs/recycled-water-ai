"""
train.py — Global GBM model training and evaluation
Forecasting the Flow: AI-Driven Prediction and Optimization of
Recycled Water Demand for Global Urban Sustainability

Author : Smayna Kasibhotla, Dougherty Valley High School
Dataset: 7-city global recycled water demand (2022-2025)
Model  : Gradient Boosting Regressor (scikit-learn)
Results: R² = 0.995, MAE = 97.27 MG on held-out 2025 test set
"""

import argparse
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")

# ── Palette ───────────────────────────────────────────────────────────────────
BLUE   = "#1F4E79"
ORANGE = "#E07B39"
GREY   = "#BDBDBD"
BG     = "#F7F9FC"

# ── Hyperparameters ───────────────────────────────────────────────────────────
GBM_PARAMS = dict(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=4,
    min_samples_split=5,
    subsample=0.85,
    random_state=42,
)

FEATURES = [
    "avg_temp_F",
    "month",
    "year",
    "lag1_demand",
    "lag2_demand",
    "lag12_demand",
    "city_enc",
]
TARGET = "recycled_demand_MG"


def load_data(data_path: str) -> pd.DataFrame:
    """Load and clean the global recycled water dataset."""
    df = pd.read_csv(data_path)
    df = df[df["city"].notna() & (df["city"].str.strip() != "")].copy()
    df = df.dropna()
    df["city"] = df["city"].str.strip()
    print(f"Loaded {len(df)} rows | Cities: {sorted(df['city'].unique())}")
    return df


def engineer_features(df: pd.DataFrame):
    """Encode city labels. Lag features already present in dataset."""
    le = LabelEncoder()
    df = df.copy()
    df["city_enc"] = le.fit_transform(df["city"])
    return df, le


def split_data(df: pd.DataFrame):
    """Time-based holdout: train on 2022-2024, test on 2025."""
    df_sorted = df.sort_values(["year", "month"]).reset_index(drop=True)
    test_mask = df_sorted["year"] == df_sorted["year"].max()
    train_df  = df_sorted[~test_mask]
    test_df   = df_sorted[test_mask]
    print(f"Train: {len(train_df)} rows | Test: {len(test_df)} rows")
    return train_df, test_df


def train_model(train_df: pd.DataFrame) -> GradientBoostingRegressor:
    """Fit GBM on training data."""
    gbm = GradientBoostingRegressor(**GBM_PARAMS)
    gbm.fit(train_df[FEATURES], train_df[TARGET])
    return gbm


def evaluate(gbm, train_df, test_df) -> dict:
    """Compute and print all evaluation metrics."""
    y_train      = train_df[TARGET]
    y_test       = test_df[TARGET]
    y_pred_train = gbm.predict(train_df[FEATURES])
    y_pred_test  = gbm.predict(test_df[FEATURES])

    metrics = dict(
        mae      = mean_absolute_error(y_test, y_pred_test),
        rmse     = np.sqrt(mean_squared_error(y_test, y_pred_test)),
        r2       = r2_score(y_test, y_pred_test),
        r2_train = r2_score(y_train, y_pred_train),
    )

    print("\n=== TEST SET METRICS ===")
    print(f"  R²        : {metrics['r2']:.4f}")
    print(f"  MAE       : {metrics['mae']:.2f} MG")
    print(f"  RMSE      : {metrics['rmse']:.2f} MG")
    print(f"  R² (train): {metrics['r2_train']:.4f}")

    # Per-city breakdown
    test_copy = test_df.copy()
    test_copy["predicted"] = y_pred_test
    print("\n=== PER-CITY TEST METRICS ===")
    for city in sorted(test_copy["city"].unique()):
        sub      = test_copy[test_copy["city"] == city]
        city_mae = mean_absolute_error(sub[TARGET], sub["predicted"])
        city_r2  = r2_score(sub[TARGET], sub["predicted"])
        print(f"  {city:15s}  MAE={city_mae:.1f}  R²={city_r2:.4f}")

    # Feature importance
    fi = (
        pd.Series(gbm.feature_importances_, index=FEATURES)
        .sort_values(ascending=False)
    )
    print("\n=== FEATURE IMPORTANCE ===")
    for feat, val in fi.items():
        print(f"  {feat:20s}: {val:.4f}")

    metrics["y_pred_test"]       = y_pred_test
    metrics["y_pred_train"]      = y_pred_train
    metrics["feature_importance"] = fi
    return metrics


def climate_scenario(gbm, test_df: pd.DataFrame,
                     delta_f: float = 3.0) -> np.ndarray:
    """Apply uniform temperature increase and return warm-scenario predictions."""
    X_warm = test_df[FEATURES].copy()
    X_warm["avg_temp_F"] += delta_f
    return gbm.predict(X_warm)


def plot_results(test_df, metrics, y_pred_warm, output_path: str) -> None:
    """Generate and save the 5-panel results figure."""
    y_test    = test_df[TARGET].values
    y_pred    = metrics["y_pred_test"]
    fi        = metrics["feature_importance"]
    r2        = metrics["r2"]
    mae       = metrics["mae"]
    rmse      = metrics["rmse"]
    r2_train  = metrics["r2_train"]

    fig = plt.figure(figsize=(18, 22))
    fig.patch.set_facecolor(BG)
    gs  = gridspec.GridSpec(3, 2, figure=fig, hspace=0.42, wspace=0.32)

    # Fig 1 — Actual vs Predicted scatter
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor(BG)
    ax1.scatter(y_test, y_pred, color=BLUE, alpha=0.75, s=55,
                edgecolors="white", linewidth=0.5)
    lims = [min(y_test.min(), y_pred.min()) - 100,
            max(y_test.max(), y_pred.max()) + 100]
    ax1.plot(lims, lims, "--", color=ORANGE, linewidth=1.8, label="Perfect fit")
    ax1.set_xlabel("Actual Demand (MG)", fontsize=11)
    ax1.set_ylabel("Predicted Demand (MG)", fontsize=11)
    ax1.set_title(
        f"Figure 1: Actual vs Predicted\nR² = {r2:.4f} | MAE = {mae:.1f} MG",
        fontsize=12, fontweight="bold",
    )
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)

    # Fig 2 — Feature Importance
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor(BG)
    colors = [BLUE if i == 0 else "#4A90D9" if i < 3 else GREY
              for i in range(len(fi))]
    bars = ax2.barh(fi.index[::-1], fi.values[::-1],
                    color=colors[::-1], edgecolor="white")
    for bar, val in zip(bars, fi.values[::-1]):
        ax2.text(bar.get_width() + 0.002,
                 bar.get_y() + bar.get_height() / 2,
                 f"{val:.3f}", va="center", fontsize=9)
    ax2.set_xlabel("Importance Score", fontsize=11)
    ax2.set_title("Figure 2: Feature Importance", fontsize=12,
                  fontweight="bold")
    ax2.grid(True, alpha=0.3, axis="x")

    # Fig 3 — Time series all cities
    ax3 = fig.add_subplot(gs[1, :])
    ax3.set_facecolor(BG)
    x_pos = np.arange(len(test_df))
    ax3.plot(x_pos, y_test, color=GREY, linewidth=1.2,
             label="Actual", alpha=0.7)
    ax3.plot(x_pos, y_pred, color=ORANGE, linewidth=1.8,
             label="Predicted", alpha=0.9)
    for i in range(1, len(test_df)):
        if test_df["city"].iloc[i] != test_df["city"].iloc[i - 1]:
            ax3.axvline(x=i, color="#999999", linewidth=0.8, linestyle=":")
            ax3.text(i + 0.3, y_test.max() * 0.95,
                     test_df["city"].iloc[i], fontsize=7.5,
                     rotation=45, va="top", color="#444444")
    ax3.text(0.3, y_test.max() * 0.97,
             test_df["city"].iloc[0], fontsize=7.5,
             rotation=45, va="top", color="#444444")
    ax3.set_xlabel("Test Observations (ordered by city & month)", fontsize=11)
    ax3.set_ylabel("Recycled Demand (MG)", fontsize=11)
    ax3.set_title(
        "Figure 3: Actual vs Predicted — Test Set (All Cities, 2025)",
        fontsize=12, fontweight="bold",
    )
    ax3.legend(fontsize=10)
    ax3.grid(True, alpha=0.3)

    # Fig 4 — Residuals
    ax4 = fig.add_subplot(gs[2, 0])
    ax4.set_facecolor(BG)
    residuals = y_test - y_pred
    ax4.scatter(y_pred, residuals, color=BLUE, alpha=0.7, s=50,
                edgecolors="white", linewidth=0.5)
    ax4.axhline(0, color=ORANGE, linewidth=1.8, linestyle="--")
    ax4.set_xlabel("Predicted Demand (MG)", fontsize=11)
    ax4.set_ylabel("Residual (Actual - Predicted)", fontsize=11)
    ax4.set_title(
        "Figure 4: Residual Plot\n(random scatter = no systematic error)",
        fontsize=12, fontweight="bold",
    )
    ax4.grid(True, alpha=0.3)

    # Fig 5 — Climate scenario
    ax5 = fig.add_subplot(gs[2, 1])
    ax5.set_facecolor(BG)
    x_range      = np.arange(len(y_pred))
    avg_increase = (y_pred_warm - y_pred).mean()
    ax5.plot(x_range, y_pred,      color=BLUE,   linewidth=2,
             label="Baseline", alpha=0.9)
    ax5.plot(x_range, y_pred_warm, color=ORANGE, linewidth=2,
             label="+3F Warming", alpha=0.9)
    ax5.fill_between(x_range, y_pred, y_pred_warm, alpha=0.15, color=ORANGE)
    ax5.set_xlabel("Test Observations (2025)", fontsize=11)
    ax5.set_ylabel("Predicted Demand (MG)", fontsize=11)
    ax5.set_title(
        f"Figure 5: Climate Scenario (+3F)\n"
        f"Avg demand increase: +{avg_increase:.1f} MG/month",
        fontsize=12, fontweight="bold",
    )
    ax5.legend(fontsize=10)
    ax5.grid(True, alpha=0.3)

    fig.suptitle(
        "Gradient Boosting Model - Recycled Water Demand Forecasting\n"
        "Global 7-City Dataset (2022-2025)",
        fontsize=15, fontweight="bold", y=0.98,
    )
    metrics_text = (
        f"Test Set:  R2 = {r2:.4f}  |  MAE = {mae:.2f} MG  |  "
        f"RMSE = {rmse:.2f} MG  |  Train R2 = {r2_train:.4f}"
    )
    fig.text(
        0.5, 0.955, metrics_text, ha="center", fontsize=11,
        bbox=dict(boxstyle="round,pad=0.4", facecolor=BLUE, alpha=0.9),
        color="white",
    )

    plt.savefig(output_path, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close()
    print(f"\nPlot saved -> {output_path}")


def save_predictions(test_df: pd.DataFrame, y_pred: np.ndarray,
                     output_path: str) -> None:
    """Save predictions alongside actuals to CSV."""
    out = test_df[["city", "year", "month", "avg_temp_F", TARGET]].copy()
    out["predicted_MG"] = y_pred.round(2)
    out["residual"]     = (test_df[TARGET].values - y_pred).round(2)
    out["pct_error"]    = (
        (np.abs(test_df[TARGET].values - y_pred) / test_df[TARGET].values) * 100
    ).round(2)
    out.to_csv(output_path, index=False)
    print(f"Predictions saved -> {output_path}")


def parse_args():
    p = argparse.ArgumentParser(
        description="Train GBM on global recycled water dataset"
    )
    p.add_argument(
        "--data",
        default="data/global_recycled_water_full_dataset_rounded.csv",
        help="Path to input CSV",
    )
    p.add_argument(
        "--results", default="results",
        help="Directory for output files",
    )
    return p.parse_args()


def main():
    args        = parse_args()
    results_dir = Path(args.results)
    results_dir.mkdir(parents=True, exist_ok=True)

    df, le              = engineer_features(load_data(args.data))
    train_df, test_df   = split_data(df)
    gbm                 = train_model(train_df)
    metrics             = evaluate(gbm, train_df, test_df)
    y_pred_warm         = climate_scenario(gbm, test_df)

    plot_results(
        test_df, metrics, y_pred_warm,
        str(results_dir / "gbm_results.png"),
    )
    save_predictions(
        test_df, metrics["y_pred_test"],
        str(results_dir / "gbm_predictions.csv"),
    )


if __name__ == "__main__":
    main()
