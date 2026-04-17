"""
optimize.py — Constrained linear optimization for recycled water allocation
Forecasting the Flow: AI-Driven Prediction and Optimization of
Recycled Water Demand for Global Urban Sustainability

Takes GBM demand predictions and allocates supply across four sectors
under a configurable supply constraint (default: 80% drought scenario).

Sectors (by priority):
    1. Agriculture   — highest priority
    2. Residential   — high priority
    3. Industrial    — medium priority
    4. Landscaping   — lowest priority (reduced first under constraints)
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import linprog

# ── Palette ───────────────────────────────────────────────────────────────────
BLUE   = "#1F4E79"
ORANGE = "#E07B39"
GREEN  = "#2E7D32"
GREY   = "#BDBDBD"
BG     = "#F7F9FC"

# ── Sector demand shares (proportions summing to 1.0) ─────────────────────────
# Based on typical California recycled water use breakdown
SECTOR_SHARES = {
    "Agriculture":  0.40,
    "Residential":  0.30,
    "Industrial":   0.20,
    "Landscaping":  0.10,
}

# Priority weights used in objective function (higher = protected more)
SECTOR_PRIORITY = {
    "Agriculture":  4,
    "Residential":  3,
    "Industrial":   2,
    "Landscaping":  1,
}


def compute_sector_demands(total_demand_mg: float) -> dict:
    """Break total predicted demand into sector demands."""
    return {
        sector: total_demand_mg * share
        for sector, share in SECTOR_SHARES.items()
    }


def optimize_allocation(sector_demands: dict,
                        supply_fraction: float = 0.80) -> dict:
    """
    Maximize weighted allocation subject to:
      (1) sum(allocations) <= available_supply
      (2) allocation[i] <= sector_demand[i]

    Uses scipy.optimize.linprog (minimization of negative objective).

    Args:
        sector_demands   : dict of {sector: demand_MG}
        supply_fraction  : fraction of total demand available (e.g. 0.80)

    Returns:
        dict of {sector: allocated_MG}
    """
    sectors   = list(sector_demands.keys())
    demands   = np.array([sector_demands[s] for s in sectors])
    weights   = np.array([SECTOR_PRIORITY[s] for s in sectors], dtype=float)
    total_sup = demands.sum() * supply_fraction

    # linprog minimizes c @ x; we maximize weights @ x → minimize -weights @ x
    c        = -weights
    n        = len(sectors)

    # Inequality: sum(x) <= total_supply  → A_ub @ x <= b_ub
    A_ub = np.ones((1, n))
    b_ub = np.array([total_sup])

    # Bounds: 0 <= x[i] <= demand[i]
    bounds = [(0, d) for d in demands]

    result = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")

    if result.status != 0:
        raise RuntimeError(f"Optimization failed: {result.message}")

    return dict(zip(sectors, result.x.round(2)))


def summarize(sector_demands: dict, allocations: dict,
              supply_fraction: float) -> None:
    """Print allocation summary to stdout."""
    total_demand   = sum(sector_demands.values())
    total_supply   = total_demand * supply_fraction
    total_alloc    = sum(allocations.values())

    print(f"\n{'=' * 55}")
    print(f"  OPTIMIZATION RESULTS  (supply = {supply_fraction:.0%} of demand)")
    print(f"{'=' * 55}")
    print(f"  {'Sector':<15} {'Demand':>10} {'Allocated':>10} {'Coverage':>9}")
    print(f"  {'-' * 46}")
    for sector in sector_demands:
        d = sector_demands[sector]
        a = allocations[sector]
        print(f"  {sector:<15} {d:>9.2f}  {a:>9.2f}  {a/d*100:>7.1f}%")
    print(f"  {'-' * 46}")
    print(f"  {'TOTAL':<15} {total_demand:>9.2f}  {total_alloc:>9.2f}  "
          f"{total_alloc/total_supply*100:>7.1f}%")
    print(f"\n  Available supply : {total_supply:.2f} MG")
    print(f"  Total allocated  : {total_alloc:.2f} MG")


def plot_allocation(sector_demands: dict, allocations: dict,
                    supply_fraction: float, output_path: str) -> None:
    """Bar chart comparing sector demand vs allocation."""
    sectors  = list(sector_demands.keys())
    demands  = [sector_demands[s] for s in sectors]
    allocs   = [allocations[s]    for s in sectors]
    x        = np.arange(len(sectors))
    width    = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)

    bars1 = ax.bar(x - width / 2, demands, width, label="Predicted Demand",
                   color=BLUE,   edgecolor="white", alpha=0.9)
    bars2 = ax.bar(x + width / 2, allocs,  width, label="Optimized Allocation",
                   color=ORANGE, edgecolor="white", alpha=0.9)

    # Value labels
    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f"{bar.get_height():.0f}", ha="center", va="bottom",
                fontsize=9, color=BLUE)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f"{bar.get_height():.0f}", ha="center", va="bottom",
                fontsize=9, color=ORANGE)

    ax.set_xticks(x)
    ax.set_xticklabels(sectors, fontsize=11)
    ax.set_ylabel("Recycled Water (MG)", fontsize=11)
    ax.set_title(
        f"Figure 6. Sectoral Demand vs Optimized Allocation\n"
        f"Supply constraint: {supply_fraction:.0%} of total predicted demand",
        fontsize=12, fontweight="bold",
    )
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close()
    print(f"Allocation chart saved -> {output_path}")


def run_from_predictions(predictions_csv: str,
                         supply_fraction: float,
                         results_dir: str) -> None:
    """
    Load GBM predictions CSV and run optimization on aggregated demand.
    Entry point when called after train.py.
    """
    df           = pd.read_csv(predictions_csv)
    total_demand = df["predicted_MG"].sum()
    print(f"\nLoaded {len(df)} predictions | Total demand: {total_demand:.2f} MG")

    sector_demands = compute_sector_demands(total_demand)
    allocations    = optimize_allocation(sector_demands, supply_fraction)
    summarize(sector_demands, allocations, supply_fraction)

    results_path = Path(results_dir)
    results_path.mkdir(parents=True, exist_ok=True)

    plot_allocation(
        sector_demands, allocations, supply_fraction,
        str(results_path / "optimization_results.png"),
    )

    # Save allocation table
    out = pd.DataFrame({
        "sector":       list(sector_demands.keys()),
        "demand_MG":    [round(v, 2) for v in sector_demands.values()],
        "allocated_MG": [round(allocations[s], 2)
                         for s in sector_demands.keys()],
        "coverage_pct": [
            round(allocations[s] / sector_demands[s] * 100, 1)
            for s in sector_demands.keys()
        ],
    })
    out_path = str(results_path / "optimization_allocation.csv")
    out.to_csv(out_path, index=False)
    print(f"Allocation table saved -> {out_path}")


def parse_args():
    p = argparse.ArgumentParser(
        description="Optimize recycled water allocation from GBM predictions"
    )
    p.add_argument(
        "--predictions",
        default="results/gbm_predictions.csv",
        help="Path to predictions CSV from train.py",
    )
    p.add_argument(
        "--supply", type=float, default=0.80,
        help="Supply fraction (0.0-1.0). Default 0.80 = 80%% drought scenario",
    )
    p.add_argument(
        "--results", default="results",
        help="Directory for output files",
    )
    return p.parse_args()


def main():
    args = parse_args()
    run_from_predictions(args.predictions, args.supply, args.results)


if __name__ == "__main__":
    main()
